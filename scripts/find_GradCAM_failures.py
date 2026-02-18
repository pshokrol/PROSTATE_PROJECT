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
    p = argparse.ArgumentParser(description="Find best FP/FN cases (ResNet classifier) with Grad-CAM overlays.")
    p.add_argument("--img_dir", type=Path, default=Path("data/prostatex/images/T2"))
    p.add_argument("--msk_dir", type=Path, default=Path("data/prostatex/masks/T2"))
    p.add_argument("--ckpt", type=Path, default=Path("models/gradcam/resnet18_prostate_slice.pt"))
    p.add_argument("--out_dir", type=Path, default=Path("results/failure_cases/gradcam"))
    p.add_argument("--resize", type=int, default=256)
    p.add_argument("--scan_slices_per_vol", type=int, default=40)
    p.add_argument("--threshold", type=float, default=0.5)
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
    if not pairs:
        raise RuntimeError("No image/mask pairs found. Check --img_dir/--msk_dir.")
    return pairs


def load_model(ckpt: Path, device: str):
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(sd)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_prob1(model, xb):
    logits = model(xb)
    return torch.softmax(logits, dim=1)[0, 1].item()


def make_input_tensor(x2d: np.ndarray, resize: int, device: str):
    x = cv2.resize(x2d, (resize, resize), interpolation=cv2.INTER_LINEAR)
    x3 = np.stack([x, x, x], axis=0)
    xb = torch.from_numpy(x3).unsqueeze(0).float().to(device)
    return x, xb  # resized single-channel + tensor


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(args.img_dir, args.msk_dir)
    model = load_model(args.ckpt, args.device)

    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])

    best_fp = None  # (p1, ip, z, viz)
    best_fn = None  # (p1, ip, z, viz)

    for ip, mp in tqdm(pairs, desc="scanning volumes"):
        img = load_nii(ip)
        msk = load_nii(mp)
        if img.ndim == 4:
            img = img[..., 0]
        if msk.ndim == 4:
            msk = msk[..., 0]

        z_total = min(img.shape[-1], msk.shape[-1])

        center = z_total // 2
        half = args.scan_slices_per_vol // 2
        z_start = max(0, center - half)
        z_end = min(z_total, center + half)

        for z in range(z_start, z_end):
            gt = 1 if (msk[..., z] > 0).any() else 0
            x2d = normalize01(img[..., z])

            x_resized, xb = make_input_tensor(x2d, args.resize, args.device)
            p1 = predict_prob1(model, xb)
            pred = 1 if p1 >= args.threshold else 0

            # Grad-CAM overlay
            grayscale_cam = cam(input_tensor=xb)[0]
            rgb = np.stack([x_resized, x_resized, x_resized], axis=-1)
            viz = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)

            # False positive: gt=0 pred=1, want high confidence
            if gt == 0 and pred == 1:
                if (best_fp is None) or (p1 > best_fp[0]):
                    best_fp = (p1, ip, z, viz)

            # False negative: gt=1 pred=0, want low confidence
            if gt == 1 and pred == 0:
                if (best_fn is None) or (p1 < best_fn[0]):
                    best_fn = (p1, ip, z, viz)

    if best_fp:
        p1, ip, z, viz = best_fp
        out = args.out_dir / f"FP_p{p1:.3f}_z{z}_{ip.name}.png"
        cv2.imwrite(str(out), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
        print("Saved false positive:", out)
    else:
        print("No false positives found at threshold", args.threshold)

    if best_fn:
        p1, ip, z, viz = best_fn
        out = args.out_dir / f"FN_p{p1:.3f}_z{z}_{ip.name}.png"
        cv2.imwrite(str(out), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
        print("Saved false negative:", out)
    else:
        print("No false negatives found at threshold", args.threshold)


if __name__ == "__main__":
    main()
