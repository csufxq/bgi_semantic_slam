#!/usr/bin/env python3
"""Download FoundationStereo ViT-Small (11-33-40) pretrained weights."""
import os
import subprocess
import sys

for _k in ("ALL_PROXY", "all_proxy"):
    if os.environ.get(_k, "").startswith("socks://"):
        os.environ.pop(_k, None)

from huggingface_hub import HfApi, snapshot_download

out_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "third_party", "FoundationStereo", "pretrained_models")
)
os.makedirs(out_dir, exist_ok=True)

api = HfApi()
downloaded = False
for repo_id in ["Felix-Zhenghao/FoundationStereo", "vitaebin/foundation-stereo-model"]:
    try:
        files = api.list_repo_files(repo_id)
        print(f"Repo {repo_id} files:", files[:20])
        matched = [f for f in files if "11-33-40" in f]
        if matched:
            print("Matched 11-33-40 files:", matched)
            p = snapshot_download(repo_id, local_dir=out_dir, allow_patterns=["*11-33-40*"])
            print("Downloaded to:", p)
            downloaded = True
            break
    except Exception as e:
        print(f"Checking {repo_id} failed:", e)

if not downloaded:
    print("Falling back to official Google Drive folder via gdown ...")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "gdown",
            "--folder",
            "https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf",
            "-O",
            out_dir,
        ]
    )
