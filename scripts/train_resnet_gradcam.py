#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

try:
    from torchvision.models import resnet18
except Exception as e:
    raise RuntimeError(
        "torchvision is required. Install: pip install torchvision"
    ) from e


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a slice-level ResNet18 classifier and export Grad-CAM overlays.")
    p.add_argument("--img_dir", type=Path, default=Path("data/prostatex/images/T2"))
    p.add_argument("--msk_dir", type=Path, default=Path("data/prostatex/masks/T2"))
    p.add_argument("--resize", type=int, default=256)
    p.add_argument("--max_slices_per_vol", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)

    # Output locations (GitHub-friendly)
    p.add_argument("--ckpt_path", type=Path, default=Path("models/gradcam/resnet18_prostate_slice.pt"))
    p.add_argument("--overlay_dir", type=Path, default=Path("results/gradcam/overlays"))
    p.add_argument("--num_overlays", type=int, default=16)

    # Device
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_nii(path: Path) -> np.ndarray:
    return nib.load(str(path)).get_fdata().astype(np.float32)


def normalize01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def case_id(path: Path) -> str:
    m = re.search(r"(ProstateX-\d+)", path.name, flags=re.IGNORECASE)
    return m.group(1).lower() if m else path.stem.lower()


def build_pairs(img_dir: Path, msk_dir: Path) -> list[tuple[Path, Path]]:
    imgs = sorted(img_dir.glob("*.nii*"))
    msks = sorted(msk_dir.glob("*.nii*"))

    if len(imgs) == 0 or len(msks) == 0:
        raise FileNotFoundError(f"Expected NIfTI files. Found {len(imgs)} images and {len(msks)} masks.")

    img_map = {case_id(p): p for p in imgs}
    msk_map = defaultdict(list)
    for p in msks:
        msk_map[case_id(p)].append(p)

    pairs: list[tuple[Path, Path]] = []
    missing = 0
    for cid, ip in img_map.items():
        if cid not in msk_map:
            missing += 1
            continue
        best_mask = max(msk_map[cid], key=lambda x: x.stat().st_size)
        pairs.append((ip, best_mask))

    if missing:
        print(f"Warning: {missing} images had no matching mask by case-id.")
    if not pairs:
        raise RuntimeError("No image/mask pairs matched by case-id.")
    print(f"Paired {len(pairs)} volumes.")
    return pairs


class SliceDataset(Dataset):
    """
    Creates 2D slices from paired (image, mask) volumes.
    Label = 1 if mask has any positive pixel in that slice else 0.
    """
    def __init__(self, pairs: list[tuple[Path, Path]], resize: int, max_slices_per_vol: int):
        self.items: list[tuple[Path, Path, int]] = []
        self.resize = resize

        for ip, mp in pairs:
            img = load_nii(ip)
            msk = load_nii(mp)
            if img.ndim == 4:
                img = img[..., 0]
            if msk.ndim == 4:
                msk = msk[..., 0]

            z_total = min(img.shape[-1], msk.shape[-1])
            center = z_total // 2
            half = max_slices_per_vol // 2
            z_start = max(0, center - half)
            z_end = min(z_total, center + half)

            for z in range(z_start, z_end):
                self.items.append((ip, mp, z))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        ip, mp, z = self.items[idx]
        img = load_nii(ip)
        msk = load_nii(mp)
        if img.ndim == 4:
            img = img[..., 0]
        if msk.ndim == 4:
            msk = msk[..., 0]

        z_max = min(img.shape[-1], msk.shape[-1])
        z = min(z, z_max - 1)

        x = normalize01(img[..., z])
        ymask = (msk[..., z] > 0).astype(np.uint8)
        y = 1 if ymask.sum() > 0 else 0

        x = cv2.resize(x, (self.resize, self.resize), interpolation=cv2.INTER_LINEAR)
        x3 = np.stack([x, x, x], axis=0)  # (3,H,W)
        return torch.from_numpy(x3).float(), torch.tensor(y).long()


def train_one_epoch(model, loader, opt, loss_fn, device: str):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in tqdm(loader, desc="train", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        opt.step()

        total_loss += loss.item() * xb.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += xb.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def eval_one_epoch(model, loader, loss_fn, device: str):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    probs, labels = [], []

    for xb, yb in tqdm(loader, desc="val", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = loss_fn(logits, yb)

        total_loss += loss.item() * xb.size(0)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += xb.size(0)

        p1 = torch.softmax(logits, dim=1)[:, 1]
        probs += p1.detach().cpu().tolist()
        labels += yb.detach().cpu().tolist()

    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    return total_loss / max(total, 1), correct / max(total, 1), auc



def save_gradcam_overlays(model, dataset, overlay_dir, device: str, n: int):
    overlay_dir.mkdir(parents=True, exist_ok=True)

    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    idxs = np.linspace(0, len(dataset) - 1, num=min(n, len(dataset)), dtype=int)

    model.eval()  # important

    for k, idx in enumerate(idxs):
        xb, yb = dataset[idx]
        input_tensor = xb.unsqueeze(0).to(device)

        # Grad-CAM requires gradients
        with torch.enable_grad():
            grayscale_cam = cam(input_tensor=input_tensor)[0]

        img = xb[0].numpy()
        rgb = np.stack([img, img, img], axis=-1)
        rgb = np.clip(rgb, 0, 1)

        visualization = show_cam_on_image(rgb, grayscale_cam, use_rgb=True)
        out_path = overlay_dir / f"gradcam_{k:03d}_label{int(yb)}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))

    print(f"Saved Grad-CAM overlays to: {overlay_dir}")



def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    args.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    args.overlay_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(args.img_dir, args.msk_dir)
    train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=args.seed)

    train_ds = SliceDataset(train_pairs, resize=args.resize, max_slices_per_vol=args.max_slices_per_vol)
    val_ds = SliceDataset(val_pairs, resize=args.resize, max_slices_per_vol=args.max_slices_per_vol)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, opt, loss_fn, device)
        va_loss, va_acc, va_auc = eval_one_epoch(model, val_loader, loss_fn, device)
        print(
            f"epoch {epoch+1}/{args.epochs} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.3f} auc {va_auc:.3f}"
        )

    torch.save(model.state_dict(), args.ckpt_path)
    print("Saved checkpoint:", args.ckpt_path)

    save_gradcam_overlays(model, val_ds, args.overlay_dir, device, n=args.num_overlays)


if __name__ == "__main__":
    main()
