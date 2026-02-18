#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import nibabel as nib
import torch
from tqdm import tqdm
from monai.networks.nets import UNet


def parse_args():
    p = argparse.ArgumentParser(description="Find worst UNet segmentation slices by Dice and save overlays.")
    p.add_argument("--img_dir", type=Path, default=Path("data/prostatex/images/T2"))
    p.add_argument("--msk_dir", type=Path, default=Path("data/prostatex/masks/T2"))
    p.add_argument("--model", type=Path, default=Path("models/unet/unet2d_t2_best.pt"))
    p.add_argument("--out_dir", type=Path, default=Path("results/unet/failures"))
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def case_id(p: Path) -> str:
    m = re.search(r"(ProstateX-\d+)", p.name, flags=re.IGNORECASE)
    return m.group(1).lower() if m else p.stem.lower()


def load_nii(p: Path) -> np.ndarray:
    return nib.load(str(p)).get_fdata().astype(np.float32)


def norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device

    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device).eval()

    imgs = sorted(args.img_dir.glob("*.nii*"))
    msks = sorted(args.msk_dir.glob("*.nii*"))
    mmap = {case_id(m): m for m in msks}

    records = []

    for ip in tqdm(imgs, desc="scanning volumes"):
        cid = case_id(ip)
        if cid not in mmap:
            continue

        img = load_nii(ip)
        msk = load_nii(mmap[cid])
        if img.ndim == 4:
            img = img[..., 0]
        if msk.ndim == 4:
            msk = msk[..., 0]

        z_total = min(img.shape[-1], msk.shape[-1])
        for z in range(z_total):
            x = norm01(img[..., z])
            y = (msk[..., z] > 0).astype(np.float32)

            xt = torch.from_numpy(x)[None, None].to(device)
            with torch.no_grad():
                pr = torch.sigmoid(model(xt))[0, 0].cpu().numpy() > args.threshold

            inter = (pr & (y > 0)).sum()
            union = pr.sum() + y.sum()
            dice = (2 * inter) / (union + 1e-6)

            records.append((dice, ip, z, x, y, pr))

    records.sort(key=lambda t: t[0])
    if not records:
        raise RuntimeError("No records found. Check image/mask directories.")

    for i in range(min(args.top_k, len(records))):
        d, ip, z, x, y, pr = records[i]
        vis = np.dstack([x * 255] * 3).astype(np.uint8)
        vis[y > 0] = (0, 255, 0)   # GT green
        vis[pr > 0] = (0, 0, 255)  # Pred red
        out = args.out_dir / f"fail_{i:02d}_dice_{d:.2f}_z{z}_{ip.name}.png"
        cv2.imwrite(str(out), vis)

    print("Saved failure examples to:", args.out_dir)


if __name__ == "__main__":
    main()

