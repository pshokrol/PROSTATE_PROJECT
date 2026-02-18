#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
from tqdm import tqdm
from torchvision.models import resnet18

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


def parse_args():
    p = argparse.ArgumentParser(description="Export top-K best Grad-CAM overlays on positive (masked) slices.")
    p.add_argument("--img_dir", type=Path, default=Path("data/prostatex/images/T2"))
    p.add_argument("--msk_dir", type=Path, default=Path("data/prostatex/masks/T2"))
    p.add_argument("--ckpt", type=Path, default=Path("models/gradcam/resnet18_prostate_slice.pt"))
    p.add_argument("--out_dir", type=Path, default=Path("results/gradcam/best"))
    p.add_argument("--top_k", type=int, default=12)
    p.add_argument("--resize", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_nii(path: Path) -> np.ndarray:
    return nib.load(str(path)).get_fdata().astype(np.float32)


def normalize01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def case_id(path: Path) -> str:
    m = re.search(r"(ProstateX-\d+)", path.name, flags=re.IGNORECASE)
    return m.group(1).lower() if m else path.stem.lower()


def build_pairs(img_dir: Path, msk_dir: Path):
    imgs = sorted(img_dir.glob("*.nii*"))
    msks = sorted(msk_dir.glob("*.nii*"))
    img_map = {case_id(p): p for p in imgs}
    msk_map = {case_id(p): p for p in msks}
    pairs = [(img_map[k], msk_map[k]) for k in img_map.keys() if k in msk_map]
    return pairs


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(args.img_dir, args.msk_dir)
    if not pairs:
        raise RuntimeError("No image/mask pairs found. Check --img_dir/--msk_dir")

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.to(args.device).eval()

    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

    scored = []
    for ip, mp in tqdm(pairs, desc="scoring volumes"):
        img = load_nii(ip)
        msk = load_nii(mp)
        if img.ndim == 4:
            img = img[..., 0]
        if msk.ndim == 4:
            msk = msk[..., 0]

        z_total = min(img.shape[-1], msk.shape[-1])
        for z in range(z_total):
            mask = (msk[..., z] > 0).astype(np.uint8)
            if mask.sum() == 0:
                continue

            x = normalize01(img[..., z])
            x = cv2.resize(x, (args.resize, args.resize), interpolation=cv2.INTER_LINEAR)
            x3 = np.stack([x, x, x], axis=0)
            xb = torch.from_numpy(x3).unsqueeze(0).float().to(args.device)

            with torch.no_grad():
                logits = model(xb)
                prob1 = torch.softmax(logits, dim=1)[0, 1].item()

            scored.append((prob1, ip, z, x))

    scored.sort(reverse=True, key=lambda t: t[0])
    if not scored:
        raise RuntimeError("No positive (lesion) slices found based on masks.")

    for i, (p1, ip, z, x) in enumerate(scored[: args.top_k]):
        xb = torch.from_numpy(np.stack([x, x, x], axis=0)).unsqueeze(0).float().to(args.device)
        grayscale_cam = cam(input_tensor=xb)[0]
        rgb = np.stack([x, x, x], axis=-1)
        viz = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)

        out = args.out_dir / f"best_{i:02d}_p{p1:.3f}_z{z}_{ip.name}.png"
        cv2.imwrite(str(out), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))

    print("Saved best Grad-CAM examples to:", args.out_dir)


if __name__ == "__main__":
    main()
