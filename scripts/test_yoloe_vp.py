#!/usr/bin/env python3
"""Build a robust multi-view zero-shot Visual Prompt Embedding (SAVPE) for tree trunks
using lightweight YOLOE-11s-seg (27 MB, zero MobileCLIP needed at runtime),
apply mask-containment NMS to eliminate duplicate partial-trunk detections,
save `config/tree_trunk_pe.pt` (2 KB), and benchmark on Frame 10 / 200 / 500 / 800.
"""

import argparse
import os
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

PALETTE = [
    (255, 65, 54), (46, 204, 64), (0, 140, 255), (255, 220, 0),
    (240, 50, 230), (0, 230, 220), (255, 133, 27), (170, 255, 60),
    (177, 13, 201), (255, 105, 180), (60, 240, 160), (255, 195, 113),
]


def filter_duplicate_masks(masks_raw, boxes, confs, H, W, overlap_thresh=0.40, min_area=350):
    """Resize masks to (H, W) and suppress lower-confidence duplicate/sub-part trunk masks."""
    order = np.argsort(-confs)
    kept_masks, kept_boxes, kept_confs = [], [], []
    for idx in order:
        m = cv2.resize(masks_raw[idx], (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
        area = int(m.sum())
        if area < min_area:
            continue
        is_dup = False
        for km in kept_masks:
            inter = int(np.logical_and(m, km).sum())
            if inter / max(1, min(area, int(km.sum()))) > overlap_thresh:
                is_dup = True
                break
        if not is_dup:
            kept_masks.append(m)
            kept_boxes.append(boxes[idx])
            kept_confs.append(float(confs[idx]))
    return kept_masks, kept_boxes, kept_confs


def draw_instances(img_bgr, masks, boxes, confs):
    vis = img_bgr.copy()
    for i, m in enumerate(masks):
        rgb = PALETTE[i % len(PALETTE)]
        bgr = (rgb[2], rgb[1], rgb[0])
        vis[m] = (0.45 * vis[m] + 0.55 * np.array(bgr, dtype=np.float32)).astype(np.uint8)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, bgr, 2)
        x1, y1, _, _ = [int(v) for v in boxes[i]]
        cv2.putText(vis, f"T{i} {confs[i]:.2f}", (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2)
    return vis


def build_multiview_vpe(model_path, work_dir, imgsz=960):
    """Extract L2-normalized averaged SAVPE visual prompt embedding from 2 reference frames (Frame 10 + 200).
    Note: Frame 500 & 800 are kept strictly unseen as held-out generalization tests!
    """
    refs = [
        (
            "000010.png",
            np.array(
                [
                    [765, 5, 855, 470],
                    [610, 180, 690, 405],
                    [190, 155, 255, 365],
                ],
                dtype=np.float32,
            ),
        ),
        (
            "000200.png",
            np.array(
                [
                    [615, 110, 720, 465],
                    [515, 210, 565, 390],
                ],
                dtype=np.float32,
            ),
        ),
    ]

    vpes = []
    for fname, boxes in refs:
        img = cv2.imread(os.path.join(work_dir, "left_rect", fname))
        vp = dict(bboxes=boxes, cls=np.zeros(len(boxes), dtype=np.int32))
        m = YOLOE(model_path)
        m.predict(img, visual_prompts=vp, predictor=YOLOEVPSegPredictor, imgsz=imgsz, verbose=False, device=0)
        vpe = m.predictor.get_vpe(img).detach().cpu().float()
        vpes.append(F.normalize(vpe, dim=-1))

    return F.normalize(torch.stack(vpes, dim=0).mean(dim=0), dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="third_party/weights/yoloe-11s-seg.pt")
    parser.add_argument("--work_dir", default="datasets/1018_00_stereo_work")
    parser.add_argument("--save_pe", default="config/tree_trunk_pe.pt")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=960)
    args = parser.parse_args()

    vpe = build_multiview_vpe(args.model_path, args.work_dir, imgsz=args.imgsz)
    os.makedirs(os.path.dirname(os.path.abspath(args.save_pe)), exist_ok=True)
    torch.save(vpe, args.save_pe)
    print(f"Saved multi-view VPE {tuple(vpe.shape)} to {args.save_pe}")

    model = YOLOE(args.model_path)
    model.set_classes(["tree trunk"], vpe)

    frames = [10, 200, 500, 800]
    imgs = [(fi, cv2.imread(f"{args.work_dir}/left_rect/{fi:06d}.png")) for fi in frames]

    # Warmup
    _ = model.predict(imgs[0][1], conf=args.conf, imgsz=args.imgsz, iou=0.45, verbose=False, device=0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    panels, times, counts = [], [], []
    for fi, img in imgs:
        H, W = img.shape[:2]
        t0 = time.perf_counter()
        res = model.predict(img, conf=args.conf, imgsz=args.imgsz, iou=0.45, verbose=False, device=0)[0]
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)

        if res.masks is not None and len(res.masks) > 0:
            masks, boxes, confs = filter_duplicate_masks(
                res.masks.data.cpu().numpy(),
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                H,
                W,
            )
        else:
            masks, boxes, confs = [], [], []

        counts.append(len(masks))
        vis = draw_instances(img, masks, boxes, confs)
        tag = os.path.basename(args.model_path).replace(".pt", "")
        cv2.putText(
            vis,
            f"{tag} (imgsz={args.imgsz}, conf={args.conf}) | F{fi} | n={len(masks)} | {dt:.1f}ms",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
        )
        panels.append(vis)

    peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(
        f"[{os.path.basename(args.model_path)}] imgsz={args.imgsz} conf={args.conf} | "
        f"mean={np.mean(times):.1f}ms ({1000/np.mean(times):.1f} FPS) | peak_vram={peak_mb:.0f} MB | counts={counts}"
    )
    out_dir = os.path.join(args.work_dir, "seg_bench")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"grid_yoloe11s_imgsz{args.imgsz}_clean.jpg")
    grid = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("Saved:", out)


if __name__ == "__main__":
    main()
