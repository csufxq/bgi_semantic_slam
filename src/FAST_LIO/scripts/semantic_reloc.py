#!/usr/bin/env python3
"""M3.3 SE(3)-Invariant Semantic Tree-Triangle Descriptor & 6-DoF Global Relocalization.

Exploits the 3 tree-trunk semantic geometric attributes extracted in M2-Part2:
  1. DBH 3D spatial anchor `p0_dbh` (at z_gnd + 1.30 m)
  2. Trunk diameter `diameter_mm` (LiDAR multi-slice circle fit / chord / vision fallback)
  3. 3D PCA principal axis `pca_axis` (skyward-oriented unit vector)

Supports 3 fair ablation modes for M3.4 experiments:
  - `pos_only`     : Baseline A — pure 3D DBH position triangle matching (no diameter, no PCA)
  - `pos_diam`     : Variant B  — 3D DBH position + trunk diameter D
  - `pos_diam_pca` : Ours C     — 3D DBH position + diameter D + 3D PCA axis (filtering + coupled SVD)
"""

from dataclasses import dataclass
from itertools import combinations
import time
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class RelocConfig:
    # Triangle construction bounds
    min_edge_m: float = 1.0
    max_edge_m: float = 22.0
    min_triangle_alt_m: float = 0.55      # Reject nearly collinear 3-tree strips
    isosceles_tol_m: float = 0.35         # Emit swapped perms when side lengths are nearly equal

    # Geometric & semantic tolerances
    edge_tol_abs_m: float = 0.32          # Max side-length discrepancy (m)
    edge_tol_rel: float = 0.04            # Relative side-length tolerance (4% of edge)
    diam_tol_abs_mm: float = 65.0         # Max vertex diameter difference (mm)
    diam_tol_rel: float = 0.32            # Relative diameter tolerance
    pca_pair_tol_deg: float = 14.0        # SE(3)-invariant inter-trunk PCA angle diff
    pca_edge_tol_deg: float = 14.0        # SE(3)-invariant PCA-to-edge angle diff
    pca_rot_tol_deg: float = 15.0         # Post-Kabsch 3D signed PCA axis alignment tol

    # Consensus verification & acceptance gates
    inlier_pos_tol_m: float = 0.42        # Max 3D DBH error for expanded inliers (m)
    min_inliers: int = 3
    min_inliers_large_submap: int = 4     # When query has >=5 trees, require >=4 consensus inliers
    max_accept_pos_rmse_m: float = 0.28   # Reject false positives with poor geometric fit
    max_accept_pca_mae_deg: float = 14.0  # Reject false positives with poor PCA fit (Ours C)
    max_cands_per_tri: int = 60           # Cap KD-Tree candidates per query triangle
    max_query_tris: int = 45              # Cap query triangles (best-conditioned by altitude)
    svd_pca_weight: float = 0.8           # Weight for coupled PCA-axis term in final Kabsch SVD


def _kabsch_se3(P_src, P_dst, V_src=None, V_dst=None, pca_weight=0.0):
    """Closed-form 6-DoF SE(3) rigid alignment (R, t) minimizing:
        sum ||R p_src + t - p_dst||^2 + pca_weight * sum ||R v_src - v_dst||^2
    with det(R) = +1.
    """
    P_src = np.asarray(P_src, dtype=np.float64)
    P_dst = np.asarray(P_dst, dtype=np.float64)
    c_src = P_src.mean(axis=0)
    c_dst = P_dst.mean(axis=0)
    H = (P_src - c_src).T @ (P_dst - c_dst)
    if V_src is not None and V_dst is not None and pca_weight > 0.0:
        H = H + float(pca_weight) * (np.asarray(V_src, dtype=np.float64).T @ np.asarray(V_dst, dtype=np.float64))
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - R @ c_src
    return R, t


def se3_error(T_est, T_gt):
    """Return (trans_err_m, rot_err_deg) between two 4x4 SE(3) transforms."""
    T_est = np.asarray(T_est, dtype=np.float64)
    T_gt = np.asarray(T_gt, dtype=np.float64)
    trans_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    R_diff = T_est[:3, :3].T @ T_gt[:3, :3]
    cos_ang = np.clip(0.5 * (float(np.trace(R_diff)) - 1.0), -1.0, 1.0)
    rot_err = float(np.degrees(np.arccos(cos_ang)))
    return trans_err, rot_err


def _triangle_geometry(pts, vecs, diams, idx_tuple):
    """Compute canonical vertex order (i0, i1, i2) so opposite edges satisfy l0 <= l1 <= l2,
    along with SE(3)-invariant descriptors.
    """
    a, b, c = idx_tuple
    pa, pb, pc = pts[a], pts[b], pts[c]
    # Opposite edge lengths: opp(a)=|b-c|, opp(b)=|a-c|, opp(c)=|a-b|
    ea = float(np.linalg.norm(pb - pc))
    eb = float(np.linalg.norm(pa - pc))
    ec = float(np.linalg.norm(pa - pb))

    order = sorted([(ea, a), (eb, b), (ec, c)], key=lambda x: x[0])
    l0, i0 = order[0]
    l1, i1 = order[1]
    l2, i2 = order[2]

    p0, p1, p2 = pts[i0], pts[i1], pts[i2]
    # Area & altitude check to avoid degenerate nearly-collinear triangles
    area2 = float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
    alt = area2 / max(l2, 1e-6)

    v0, v1, v2 = vecs[i0], vecs[i1], vecs[i2]
    # Strictly 6-DoF SE(3)-invariant pairwise PCA axis angles (signed, skyward-consistent)
    ang01 = float(np.degrees(np.arccos(np.clip(np.dot(v0, v1), -1.0, 1.0))))
    ang12 = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))
    ang20 = float(np.degrees(np.arccos(np.clip(np.dot(v2, v0), -1.0, 1.0))))

    # Strictly 6-DoF SE(3)-invariant vertex PCA-to-opposite/adjacent edge angles
    u01 = (p1 - p0) / max(l2, 1e-6)
    u12 = (p2 - p1) / max(l0, 1e-6)
    u20 = (p0 - p2) / max(l1, 1e-6)
    eang0 = float(np.degrees(np.arccos(np.clip(np.dot(v0, u01), -1.0, 1.0))))
    eang1 = float(np.degrees(np.arccos(np.clip(np.dot(v1, u12), -1.0, 1.0))))
    eang2 = float(np.degrees(np.arccos(np.clip(np.dot(v2, u20), -1.0, 1.0))))

    return {
        "verts": (i0, i1, i2),
        "edges": np.array([l0, l1, l2], dtype=np.float64),
        "alt": alt,
        "diams": np.array([diams[i0], diams[i1], diams[i2]], dtype=np.float64),
        "pca_pair_angs": np.array([ang01, ang12, ang20], dtype=np.float64),
        "pca_edge_angs": np.array([eang0, eang1, eang2], dtype=np.float64),
    }


def _enumerate_canonical_permutations(tri_dict, isosceles_tol_m):
    """Return canonical vertex order plus any near-isosceles edge-swap permutations."""
    i0, i1, i2 = tri_dict["verts"]
    l0, l1, l2 = tri_dict["edges"]
    perms = [(0, 1, 2)]
    eq01 = abs(l1 - l0) <= isosceles_tol_m
    eq12 = abs(l2 - l1) <= isosceles_tol_m
    if eq01 and eq12:
        perms = [(0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)]
    elif eq01:
        perms.append((1, 0, 2))
    elif eq12:
        perms.append((0, 2, 1))
    return perms


def _reorder_tri_by_perm(pts, vecs, diams, verts, perm):
    """Recompute descriptor features for a specific permutation of (i0, i1, i2)."""
    i0, i1, i2 = verts[perm[0]], verts[perm[1]], verts[perm[2]]
    p0, p1, p2 = pts[i0], pts[i1], pts[i2]
    l0 = float(np.linalg.norm(p1 - p2))
    l1 = float(np.linalg.norm(p0 - p2))
    l2 = float(np.linalg.norm(p0 - p1))
    v0, v1, v2 = vecs[i0], vecs[i1], vecs[i2]

    ang01 = float(np.degrees(np.arccos(np.clip(np.dot(v0, v1), -1.0, 1.0))))
    ang12 = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))
    ang20 = float(np.degrees(np.arccos(np.clip(np.dot(v2, v0), -1.0, 1.0))))

    u01 = (p1 - p0) / max(l2, 1e-6)
    u12 = (p2 - p1) / max(l0, 1e-6)
    u20 = (p0 - p2) / max(l1, 1e-6)
    eang0 = float(np.degrees(np.arccos(np.clip(np.dot(v0, u01), -1.0, 1.0))))
    eang1 = float(np.degrees(np.arccos(np.clip(np.dot(v1, u12), -1.0, 1.0))))
    eang2 = float(np.degrees(np.arccos(np.clip(np.dot(v2, u20), -1.0, 1.0))))

    return {
        "verts": (i0, i1, i2),
        "edges": np.array([l0, l1, l2], dtype=np.float64),
        "diams": np.array([diams[i0], diams[i1], diams[i2]], dtype=np.float64),
        "pca_pair_angs": np.array([ang01, ang12, ang20], dtype=np.float64),
        "pca_edge_angs": np.array([eang0, eang1, eang2], dtype=np.float64),
    }


class SemanticTreeRelocalizer:
    """Fast SE(3)-invariant tree-trunk semantic triangle database & 6-DoF relocalizer."""

    def __init__(self, landmarks, cfg: RelocConfig = None):
        """Build database from list of landmark dicts (from semantic_map.json or semantic_landmarks.json)."""
        self.cfg = cfg if cfg is not None else RelocConfig()
        t0 = time.perf_counter()

        self.landmarks = list(landmarks)
        n = len(self.landmarks)
        self.ids = np.array([int(l["id"]) for l in self.landmarks], dtype=np.int32)
        self.pts = np.array([l["p0_dbh"] for l in self.landmarks], dtype=np.float64).reshape(n, 3)
        self.vecs = np.array([l["pca_axis"] for l in self.landmarks], dtype=np.float64).reshape(n, 3)
        norms = np.linalg.norm(self.vecs, axis=1, keepdims=True)
        self.vecs = self.vecs / np.maximum(norms, 1e-12)
        self.diams = np.array([float(l["diameter_mm"]) for l in self.landmarks], dtype=np.float64)

        self.map_tree_xyz = cKDTree(self.pts) if n > 0 else None

        # Precompute pairwise distances to prune impossible edges fast
        verts_list = []
        edges_list = []
        diams_list = []
        pca_pair_list = []
        pca_edge_list = []

        if n >= 3:
            diff = self.pts[:, None, :] - self.pts[None, :, :]
            D = np.linalg.norm(diff, axis=2)
            for i, j, k in combinations(range(n), 3):
                d_ij, d_jk, d_ki = D[i, j], D[j, k], D[k, i]
                if (
                    d_ij < self.cfg.min_edge_m or d_ij > self.cfg.max_edge_m
                    or d_jk < self.cfg.min_edge_m or d_jk > self.cfg.max_edge_m
                    or d_ki < self.cfg.min_edge_m or d_ki > self.cfg.max_edge_m
                ):
                    continue
                tri = _triangle_geometry(self.pts, self.vecs, self.diams, (i, j, k))
                if tri["alt"] < self.cfg.min_triangle_alt_m:
                    continue
                verts_list.append(tri["verts"])
                edges_list.append(tri["edges"])
                diams_list.append(tri["diams"])
                pca_pair_list.append(tri["pca_pair_angs"])
                pca_edge_list.append(tri["pca_edge_angs"])

        self.num_triangles = len(verts_list)
        if self.num_triangles > 0:
            self.tri_verts = np.asarray(verts_list, dtype=np.int32)          # (K, 3)
            self.tri_edges = np.asarray(edges_list, dtype=np.float64)        # (K, 3)
            self.tri_diams = np.asarray(diams_list, dtype=np.float64)        # (K, 3)
            self.tri_pca_pair = np.asarray(pca_pair_list, dtype=np.float64)  # (K, 3)
            self.tri_pca_edge = np.asarray(pca_edge_list, dtype=np.float64)  # (K, 3)
            self.tri_kdtree = cKDTree(self.tri_edges)
        else:
            self.tri_verts = np.empty((0, 3), dtype=np.int32)
            self.tri_edges = np.empty((0, 3), dtype=np.float64)
            self.tri_diams = np.empty((0, 3), dtype=np.float64)
            self.tri_pca_pair = np.empty((0, 3), dtype=np.float64)
            self.tri_pca_edge = np.empty((0, 3), dtype=np.float64)
            self.tri_kdtree = None

        self.build_ms = (time.perf_counter() - t0) * 1000.0

    def _diam_compatible(self, d_q, d_m):
        tol = np.maximum(self.cfg.diam_tol_abs_mm, self.cfg.diam_tol_rel * np.maximum(d_q, d_m))
        return np.abs(d_q - d_m) <= tol

    def _expand_and_score(self, q_pts, q_vecs, q_diams, R, t, use_diam, use_pca, min_inl_req):
        """Transform all query trunks into map frame, find 1-to-1 inliers, and compute score."""
        q_pts_m = (R @ q_pts.T).T + t
        q_vecs_m = (R @ q_vecs.T).T

        dists, nn_idx = self.map_tree_xyz.query(q_pts_m, k=1, distance_upper_bound=self.cfg.inlier_pos_tol_m)
        cand_pairs = []
        for qi in range(len(q_pts)):
            if not np.isfinite(dists[qi]):
                continue
            mi = int(nn_idx[qi])
            if use_diam and not bool(self._diam_compatible(q_diams[qi], self.diams[mi])):
                continue
            pca_ang = float(np.degrees(np.arccos(np.clip(np.dot(q_vecs_m[qi], self.vecs[mi]), -1.0, 1.0))))
            if use_pca and pca_ang > self.cfg.pca_rot_tol_deg:
                continue
            diam_err = abs(float(q_diams[qi]) - float(self.diams[mi]))
            cand_pairs.append((float(dists[qi]), qi, mi, diam_err, pca_ang))

        # Enforce 1-to-1 map assignment (prefer closest 3D match)
        cand_pairs.sort(key=lambda x: x[0])
        used_m = set()
        inliers = []
        for pos_err, qi, mi, diam_err, pca_ang in cand_pairs:
            if mi in used_m:
                continue
            used_m.add(mi)
            inliers.append((qi, mi, pos_err, diam_err, pca_ang))

        n_inl = len(inliers)
        if n_inl < min_inl_req:
            return None

        pos_errs = np.array([x[2] for x in inliers], dtype=np.float64)
        diam_errs = np.array([x[3] for x in inliers], dtype=np.float64)
        pca_errs = np.array([x[4] for x in inliers], dtype=np.float64)
        pos_rmse = float(np.sqrt(np.mean(pos_errs ** 2)))
        diam_mae = float(np.mean(diam_errs))
        pca_mae = float(np.mean(pca_errs))

        # Unified multi-attribute consensus score (strictly toggles attributes per ablation mode)
        score = float(n_inl) - 0.55 * (pos_rmse / max(self.cfg.inlier_pos_tol_m, 1e-6))
        if use_diam:
            score -= 0.25 * min(diam_mae / max(self.cfg.diam_tol_abs_mm, 1.0), 2.0)
        if use_pca:
            score -= 0.25 * min(pca_mae / max(self.cfg.pca_rot_tol_deg, 1.0), 2.0)

        return {
            "score": score,
            "n_inliers": n_inl,
            "inliers": inliers,
            "pos_rmse_m": pos_rmse,
            "diam_mae_mm": diam_mae,
            "pca_mae_deg": pca_mae,
        }

    def relocalize(self, query_trunks, mode="pos_diam_pca"):
        """Global 6-DoF relocalization from a local submap of tree trunks (no pose prior).

        Args:
            query_trunks: list of dicts with keys `p0_local`, `v_local`, `diameter_mm`
                          (or `p0_dbh`, `pca_axis`, `diameter_mm`).
            mode: one of {"pos_only", "pos_diam", "pos_diam_pca"}.

        Returns dict with:
            success, T_map_query (4x4), matches [(q_idx, map_landmark_id)],
            n_inliers, pos_rmse_m, diam_mae_mm, pca_mae_deg,
            n_query_tris, n_geom_cands, n_sem_cands, n_hyp_evals, time_ms
        """
        t0 = time.perf_counter()
        use_diam = mode in ("pos_diam", "pos_diam_pca")
        use_pca = mode == "pos_diam_pca"

        out_fail = {
            "success": False,
            "mode": mode,
            "T_map_query": np.eye(4, dtype=np.float64),
            "matches": [],
            "n_inliers": 0,
            "pos_rmse_m": 1e9,
            "diam_mae_mm": 1e9,
            "pca_mae_deg": 1e9,
            "n_query_tris": 0,
            "n_geom_cands": 0,
            "n_sem_cands": 0,
            "n_hyp_evals": 0,
            "time_ms": 0.0,
        }

        m = len(query_trunks)
        if m < self.cfg.min_inliers or self.tri_kdtree is None or self.num_triangles == 0:
            out_fail["time_ms"] = (time.perf_counter() - t0) * 1000.0
            return out_fail

        q_pts = np.array(
            [tr.get("p0_local", tr.get("p0_dbh")) for tr in query_trunks], dtype=np.float64
        ).reshape(m, 3)
        q_vecs = np.array(
            [tr.get("v_local", tr.get("pca_axis")) for tr in query_trunks], dtype=np.float64
        ).reshape(m, 3)
        q_vecs /= np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)
        q_diams = np.array([float(tr["diameter_mm"]) for tr in query_trunks], dtype=np.float64)

        # Build query triangles (if many, prioritize well-conditioned larger-altitude triangles)
        q_tris_raw = []
        diff_q = q_pts[:, None, :] - q_pts[None, :, :]
        Dq = np.linalg.norm(diff_q, axis=2)
        for i, j, k in combinations(range(m), 3):
            d_ij, d_jk, d_ki = Dq[i, j], Dq[j, k], Dq[k, i]
            if (
                d_ij < self.cfg.min_edge_m or d_ij > self.cfg.max_edge_m
                or d_jk < self.cfg.min_edge_m or d_jk > self.cfg.max_edge_m
                or d_ki < self.cfg.min_edge_m or d_ki > self.cfg.max_edge_m
            ):
                continue
            tri = _triangle_geometry(q_pts, q_vecs, q_diams, (i, j, k))
            if tri["alt"] < self.cfg.min_triangle_alt_m:
                continue
            q_tris_raw.append(tri)

        if len(q_tris_raw) > self.cfg.max_query_tris:
            q_tris_raw.sort(key=lambda x: -x["alt"])
            q_tris_raw = q_tris_raw[: self.cfg.max_query_tris]

        n_query_tris = len(q_tris_raw)
        if n_query_tris == 0:
            out_fail["time_ms"] = (time.perf_counter() - t0) * 1000.0
            return out_fail

        n_geom_cands = 0
        n_sem_cands = 0
        n_hyp_evals = 0
        seen_seed_maps = set()
        best = None
        min_inl_req = self.cfg.min_inliers_large_submap if m >= 5 else self.cfg.min_inliers

        for qtri in q_tris_raw:
            edges = qtri["edges"]
            tol_vec = np.maximum(self.cfg.edge_tol_abs_m, self.cfg.edge_tol_rel * edges)
            search_r = float(np.linalg.norm(tol_vec))
            cand_ids = self.tri_kdtree.query_ball_point(edges, r=search_r)
            if not cand_ids:
                continue

            cand_idx = np.asarray(cand_ids, dtype=np.int32)
            # Exact per-edge box check
            m_edges = self.tri_edges[cand_idx]
            edge_ok = np.all(np.abs(m_edges - edges[None, :]) <= tol_vec[None, :], axis=1)
            cand_idx = cand_idx[edge_ok]
            if len(cand_idx) == 0:
                continue

            # Keep closest candidates by L2 edge distance if too many
            if len(cand_idx) > self.cfg.max_cands_per_tri:
                ed = np.linalg.norm(self.tri_edges[cand_idx] - edges[None, :], axis=1)
                top = np.argpartition(ed, self.cfg.max_cands_per_tri)[: self.cfg.max_cands_per_tri]
                cand_idx = cand_idx[top]

            # Evaluate canonical order (+ any near-isosceles vertex swaps)
            perms = _enumerate_canonical_permutations(qtri, self.cfg.isosceles_tol_m)
            for perm in perms:
                n_geom_cands += len(cand_idx)
                qt_p = qtri if perm == (0, 1, 2) else _reorder_tri_by_perm(q_pts, q_vecs, q_diams, qtri["verts"], perm)
                surv = np.ones(len(cand_idx), dtype=bool)

                if use_diam:
                    m_diams = self.tri_diams[cand_idx]
                    q_d = qt_p["diams"][None, :]
                    d_tol = np.maximum(self.cfg.diam_tol_abs_mm, self.cfg.diam_tol_rel * np.maximum(q_d, m_diams))
                    surv &= np.all(np.abs(m_diams - q_d) <= d_tol, axis=1)

                if use_pca and np.any(surv):
                    m_pp = self.tri_pca_pair[cand_idx]
                    m_pe = self.tri_pca_edge[cand_idx]
                    surv &= np.all(np.abs(m_pp - qt_p["pca_pair_angs"][None, :]) <= self.cfg.pca_pair_tol_deg, axis=1)
                    surv &= np.all(np.abs(m_pe - qt_p["pca_edge_angs"][None, :]) <= self.cfg.pca_edge_tol_deg, axis=1)

                kept_idx = cand_idx[surv]
                n_sem_cands += len(kept_idx)
                if len(kept_idx) == 0:
                    continue

                qv = qt_p["verts"]
                P_src_3 = q_pts[list(qv)]
                V_src_3 = q_vecs[list(qv)]

                for ci in kept_idx:
                    mv = tuple(int(x) for x in self.tri_verts[ci])
                    seed_key = (qv, mv)
                    if seed_key in seen_seed_maps:
                        continue
                    seen_seed_maps.add(seed_key)
                    n_hyp_evals += 1

                    P_dst_3 = self.pts[list(mv)]
                    V_dst_3 = self.vecs[list(mv)]
                    R, t = _kabsch_se3(
                        P_src_3,
                        P_dst_3,
                        V_src=V_src_3 if use_pca else None,
                        V_dst=V_dst_3 if use_pca else None,
                        pca_weight=0.35 if use_pca else 0.0,
                    )

                    # Fast post-Kabsch 3D signed PCA check (kills mirror-flipped hypotheses instantly)
                    if use_pca:
                        V_rot = (R @ V_src_3.T).T
                        dots = np.sum(V_rot * V_dst_3, axis=1)
                        angs = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
                        if np.any(angs > self.cfg.pca_rot_tol_deg):
                            continue

                    ev = self._expand_and_score(
                        q_pts, q_vecs, q_diams, R, t, use_diam, use_pca, min_inl_req
                    )
                    if ev is None:
                        continue
                    if best is None or ev["score"] > best["score"]:
                        best = ev

        if best is None:
            out_fail.update(
                {
                    "n_query_tris": n_query_tris,
                    "n_geom_cands": n_geom_cands,
                    "n_sem_cands": n_sem_cands,
                    "n_hyp_evals": n_hyp_evals,
                    "time_ms": (time.perf_counter() - t0) * 1000.0,
                }
            )
            return out_fail

        # Final 6-DoF SE(3) refinement over ALL consensus inliers (coupled with PCA axes in Ours C)
        q_inl_idx = [x[0] for x in best["inliers"]]
        m_inl_idx = [x[1] for x in best["inliers"]]
        R_ref, t_ref = _kabsch_se3(
            q_pts[q_inl_idx],
            self.pts[m_inl_idx],
            V_src=q_vecs[q_inl_idx] if use_pca else None,
            V_dst=self.vecs[m_inl_idx] if use_pca else None,
            pca_weight=self.cfg.svd_pca_weight if use_pca else 0.0,
        )

        # Recompute final residuals after refinement
        q_pts_m = (R_ref @ q_pts[q_inl_idx].T).T + t_ref
        q_vecs_m = (R_ref @ q_vecs[q_inl_idx].T).T
        pos_errs = np.linalg.norm(q_pts_m - self.pts[m_inl_idx], axis=1)
        pos_rmse = float(np.sqrt(np.mean(pos_errs ** 2)))
        diam_mae = float(np.mean(np.abs(q_diams[q_inl_idx] - self.diams[m_inl_idx])))
        pca_errs = np.degrees(np.arccos(np.clip(np.sum(q_vecs_m * self.vecs[m_inl_idx], axis=1), -1.0, 1.0)))
        pca_mae = float(np.mean(pca_errs))

        # Final acceptance gate (crucial for rejecting false positives / negative non-loop queries)
        accepted = pos_rmse <= self.cfg.max_accept_pos_rmse_m
        if use_pca and pca_mae > self.cfg.max_accept_pca_mae_deg:
            accepted = False

        T_map_query = np.eye(4, dtype=np.float64)
        T_map_query[:3, :3] = R_ref
        T_map_query[:3, 3] = t_ref

        matches = [(int(qi), int(self.ids[mi])) for qi, mi in zip(q_inl_idx, m_inl_idx)]
        return {
            "success": bool(accepted),
            "mode": mode,
            "T_map_query": T_map_query,
            "matches": matches,
            "n_inliers": len(matches),
            "pos_rmse_m": pos_rmse,
            "diam_mae_mm": diam_mae,
            "pca_mae_deg": pca_mae,
            "score": float(best["score"]),
            "n_query_tris": n_query_tris,
            "n_geom_cands": n_geom_cands,
            "n_sem_cands": n_sem_cands,
            "n_hyp_evals": n_hyp_evals,
            "time_ms": (time.perf_counter() - t0) * 1000.0,
        }


def refine_se3_icp_point_to_point(src_pts, dst_pts, T_init, max_corr_dist=0.35, max_iters=25, tol=1e-5):
    """Lightweight trimmed point-to-point ICP refinement (pure NumPy + SciPy cKDTree, ~5-15 ms)."""
    t0 = time.perf_counter()
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    T = np.asarray(T_init, dtype=np.float64).copy()
    if len(src) < 20 or len(dst) < 20:
        return T, {"icp_ok": False, "icp_rmse_m": 1e9, "icp_inliers": 0, "icp_ms": 0.0}

    tree = cKDTree(dst)
    prev_rmse = 1e9
    rmse = 1e9
    n_inl = 0

    for _ in range(max_iters):
        src_t = (T[:3, :3] @ src.T).T + T[:3, 3]
        dists, idx = tree.query(src_t, k=1, distance_upper_bound=max_corr_dist)
        mask = np.isfinite(dists)
        n_inl = int(mask.sum())
        if n_inl < 20:
            break
        # Trim worst 15% residuals for robustness against foliage/ground outliers
        d_ok = dists[mask]
        trim_thr = float(np.percentile(d_ok, 85))
        keep = mask & (dists <= max(trim_thr, 0.05))
        if keep.sum() < 20:
            keep = mask
        dR, dt = _kabsch_se3(src_t[keep], dst[idx[keep]])
        dT = np.eye(4, dtype=np.float64)
        dT[:3, :3] = dR
        dT[:3, 3] = dt
        T = dT @ T
        rmse = float(np.sqrt(np.mean(dists[keep] ** 2)))
        if abs(prev_rmse - rmse) < tol:
            break
        prev_rmse = rmse

    return T, {
        "icp_ok": n_inl >= 20,
        "icp_rmse_m": rmse,
        "icp_inliers": n_inl,
        "icp_ms": (time.perf_counter() - t0) * 1000.0,
    }
