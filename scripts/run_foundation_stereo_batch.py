#!/usr/bin/env python3
"""Batch run FoundationStereo on rectified stereo pairs extracted from a ROS bag.

Runs inside the `foundation_stereo` conda environment (Python 3.11 + PyTorch CUDA).
Outputs:
  - depth_npy/XXXXXX.npy  (float32 depth in meters, 0.0 = invalid)
  - vis/XXXXXX.png        (periodic RGB + disparity/depth visualizations)
"""

import argparse
import json
import os
import sys
import time

# Avoid httpx/huggingface_hub crashing on desktop `socks://` ALL_PROXY scheme
for _k in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_k, "").startswith("socks://"):
        os.environ.pop(_k, None)
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

FS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "third_party", "FoundationStereo")
)
sys.path.insert(0, FS_DIR)

from core.foundation_stereo import FoundationStereo
from core.utils.utils import InputPadder
from Utils import set_seed, vis_disparity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work_dir", required=True, help="Directory created by extract_rectified_stereo.py")
    parser.add_argument("--ckpt", required=True, help="Path to FoundationStereo model_best_bp2.pth")
    parser.add_argument("--scale", type=float, default=1.0, help="Image scale (<=1.0)")
    parser.add_argument("--valid_iters", type=int, default=16, help="GRU refinement iterations")
    parser.add_argument("--max_depth", type=float, default=60.0, help="Max valid depth in meters")
    parser.add_argument("--min_depth", type=float, default=0.3, help="Min valid depth in meters")
    parser.add_argument("--vis_every", type=int, default=50, help="Save visualization every N frames")
    parser.add_argument("--max_frames", type=int, default=0, help="0 = process all frames")
    parser.add_argument("--resume", action="store_true", help="Skip frames whose depth_npy already exists")
    parser.add_argument("--save_fp16", action="store_true", help="Save depth_npy as float16 (~half disk size)")
    args = parser.parse_args()

    set_seed(0)
    torch.autograd.set_grad_enabled(False)

    meta_path = os.path.join(args.work_dir, "meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    K_rect = np.array(meta["K_rect"], dtype=np.float32)
    baseline = float(meta["baseline"])
    fx = float(K_rect[0, 0])
    W_orig = int(meta["image_width"])
    H_orig = int(meta["image_height"])

    ckpt_cfg_path = os.path.join(os.path.dirname(args.ckpt), "cfg.yaml")
    cfg = OmegaConf.load(ckpt_cfg_path)
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = args.valid_iters
    cfg["hiera"] = 0
    cfg["scale"] = args.scale
    model_args = OmegaConf.create(cfg)

    print(f"Loading FoundationStereo ({cfg['vit_size']}) from {args.ckpt} ...")
    model = FoundationStereo(model_args)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.cuda().eval()

    left_dir = os.path.join(args.work_dir, "left_rect")
    right_dir = os.path.join(args.work_dir, "right_rect")
    depth_dir = os.path.join(args.work_dir, "depth_npy")
    vis_dir = os.path.join(args.work_dir, "vis")
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    frames = meta["frames"]
    if args.max_frames > 0:
        frames = frames[: args.max_frames]

    total = len(frames)
    t_start = time.time()
    processed = 0

    for i, fr in enumerate(frames):
        fname = fr["file"]
        stem = os.path.splitext(fname)[0]
        out_npy = os.path.join(depth_dir, f"{stem}.npy")
        if args.resume and os.path.exists(out_npy):
            continue

        img_l_bgr = cv2.imread(os.path.join(left_dir, fname), cv2.IMREAD_COLOR)
        img_r_bgr = cv2.imread(os.path.join(right_dir, fname), cv2.IMREAD_COLOR)
        img_l = cv2.cvtColor(img_l_bgr, cv2.COLOR_BGR2RGB)
        img_r = cv2.cvtColor(img_r_bgr, cv2.COLOR_BGR2RGB)

        if args.scale < 1.0:
            img_l_in = cv2.resize(img_l, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            img_r_in = cv2.resize(img_r, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        else:
            img_l_in, img_r_in = img_l, img_r

        H_in, W_in = img_l_in.shape[:2]
        t0 = torch.as_tensor(img_l_in, device="cuda", dtype=torch.float32)[None].permute(0, 3, 1, 2)
        t1 = torch.as_tensor(img_r_in, device="cuda", dtype=torch.float32)[None].permute(0, 3, 1, 2)
        padder = InputPadder(t0.shape, divis_by=32, force_square=False)
        t0, t1 = padder.pad(t0, t1)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            disp = model.forward(t0, t1, iters=args.valid_iters, test_mode=True)
        disp = padder.unpad(disp.float()).squeeze().cpu().numpy().reshape(H_in, W_in)

        if args.scale < 1.0:
            # Upsample disparity back to original 960x600 and rescale disparity values
            disp = cv2.resize(disp, (W_orig, H_orig), interpolation=cv2.INTER_LINEAR) / args.scale

        # Remove non-overlapping left-border region where right pixel < 0
        xx = np.arange(W_orig, dtype=np.float32)[None, :]
        invalid = (disp <= 0.1) | ((xx - disp) < 0)
        depth = np.zeros((H_orig, W_orig), dtype=np.float32)
        valid = ~invalid
        depth[valid] = (fx * baseline) / disp[valid]
        depth[(depth < args.min_depth) | (depth > args.max_depth)] = 0.0

        np.save(out_npy, depth.astype(np.float16) if args.save_fp16 else depth)
        processed += 1

        if args.vis_every > 0 and (i % args.vis_every == 0 or i == total - 1):
            disp_vis = vis_disparity(np.where(valid, disp, 0.0))
            disp_vis_bgr = cv2.cvtColor(disp_vis, cv2.COLOR_RGB2BGR)
            concat = np.hstack([img_l_bgr, disp_vis_bgr])
            cv2.imwrite(os.path.join(vis_dir, f"{stem}_vis.png"), concat)

        if processed % 20 == 0 or i == total - 1:
            elapsed = time.time() - t_start
            fps = processed / max(elapsed, 1e-6)
            eta = (total - i - 1) / max(fps, 1e-6)
            valid_d = depth[depth > 0]
            med_d = float(np.median(valid_d)) if valid_d.size > 0 else 0.0
            print(
                f"[{i+1:4d}/{total}] {fps:.2f} fps | ETA {eta:.0f}s | "
                f"valid={100.0*valid_d.size/depth.size:.1f}% | median_depth={med_d:.2f}m",
                flush=True,
            )

    print(f"Finished {processed} frames in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
