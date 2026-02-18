#!/usr/bin/env python3
"""
Train a 2D UNet for prostate MRI slice segmentation (GitHub-ready).

Key features:
- No hard-coded paths (all configurable via CLI)
- Cross-platform paths via pathlib
- Handles class imbalance by sampling negative slices (neg_ratio)
- Saves best checkpoint to models/ and qualitative overlays to results/
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List, Tuple

import cv2
import glob
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a 2D UNet for prostate MRI slice segmentation.")
    p.add_argument("--img_dir", type=Path, default=Path("data/prostatex/images/T2"))
    p.add_argument("--msk_dir", type=Path, default=Path("data/prostatex/masks/T2"))
    p.add_argument("--resize", type=int, default=256)

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--neg_ratio",
        type=float,
        default=1.0,
        help="How many negative slices to sample per positive slice (e.g., 1.0, 2.0).",
    )

    p.add_argument("--ckpt_path", type=Path, default=Path("models/unet/unet2d_t2_best.pt"))
    p.add_argument("--qual_dir", type=Path, default=Path("results/unet/qual"))
    p.add_argument("--num_qual", type=int, default=12)

    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def case_id(path: str) -> str:
    """
    Extract case id like ProstateX-0123 from filename.
    """
    m = re.search(r"(ProstateX-\d+)", os.path.basename(path), flags=re.IGNORECASE)
    return m.group(1).lower() if m else Path(path).stem.lower()


def load_nii(path: str) -> np.ndarray:
    return nib.load(path).get_fdata().astype(np.float32)


def normalize01(x: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def build_pairs(img_dir: Path, msk_dir: Path) -> List[Tuple[str, str]]:
    imgs = sorted(glob.glob(str(img_dir / "*.nii*")))
    msks = sorted(glob.glob(str(msk_dir / "*.nii*")))

    if not imgs or not msks:
        raise FileNotFoundError(
            f"Found {len(imgs)} imgs and {len(msks)} masks. Check --img_dir/--msk_dir."
        )

    img_map = {case_id(p): p for p in imgs}
    msk_map = {case_id(p): p for p in msks}

    pairs = [(img_map[k], msk_map[k]) for k in img_map.keys() if k in msk_map]
    missing = len(img_map) - len(pairs)
    if missing > 0:
        print(f"Warning: {missing} images had no matching mask by ProstateX id.")
    print(f"Paired {len(pairs)} volumes.")
    return pairs


class SliceSegDataset(Dataset):
    """
    Builds a slice dataset with class-balancing:
    - keeps all positive slices (mask has any >0)
    - samples negative slices at a controlled ratio (neg_ratio)
    """

    def __init__(self, pairs: List[Tuple[str, str]], resize: int, neg_ratio: float = 1.0, seed: int = 42):
        self.resize = resize
        self.vol_cache: dict = {}
        rng = np.random.default_rng(seed)

        items_pos: List[Tuple[str, str, int]] = []
        items_neg: List[Tuple[str, str, int]] = []

        for ip, mp in pairs:
            img = self._load(ip)   
            msk = self._load(mp)   
           

            z_total = min(img.shape[-1], msk.shape[-1])
            for z in range(z_total):
                is_pos = (msk[..., z] > 0).any()
                if is_pos:
                    items_pos.append((ip, mp, z))
                else:
                    items_neg.append((ip, mp, z))

        if len(items_pos) == 0:
            raise RuntimeError("No positive slices found. Check masks / directories.")

        # sample negatives
        n_neg = int(len(items_pos) * float(neg_ratio))
        n_neg = min(n_neg, len(items_neg))
        if n_neg > 0:
            neg_idx = rng.choice(len(items_neg), size=n_neg, replace=False)
            items = items_pos + [items_neg[i] for i in neg_idx]
        else:
            items = items_pos

        rng.shuffle(items)
        self.items = items

        print(
            f"SliceSegDataset: pos={len(items_pos)} "
            f"neg_sampled={n_neg} (neg_ratio={neg_ratio}) "
            f"total={len(self.items)}"
        )

    def _load(self, path: str) -> np.ndarray:
        """Load a NIfTI volume once and cache it; strips 4th dim if present."""
        if path not in self.vol_cache:
            vol = load_nii(path)
            if vol.ndim == 4:
                vol = vol[..., 0]
            self.vol_cache[path] = vol
        return self.vol_cache[path]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        ip, mp, z = self.items[idx]

        # Retrieved from cache — no disk I/O after __init__
        img = self._load(ip)
        msk = self._load(mp)

        z = min(z, min(img.shape[-1], msk.shape[-1]) - 1)

        x = normalize01(img[..., z])
        y = (msk[..., z] > 0).astype(np.float32)

        x = cv2.resize(x, (self.resize, self.resize), interpolation=cv2.INTER_LINEAR)
        y = cv2.resize(y, (self.resize, self.resize), interpolation=cv2.INTER_NEAREST)

        x = torch.from_numpy(x[None]).float()  # (1,H,W)
        y = torch.from_numpy(y[None]).float()  # (1,H,W)
        return x, y


def save_overlay(x: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> None:
    """
    x: (H,W) in [0,1]
    y_true: (H,W) in {0,1}
    y_pred: (H,W) in [0,1]
    """
    base = (x * 255).astype(np.uint8)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)

    gt = (y_true > 0.5)
    pr = (y_pred > 0.5)

    base[gt] = (0, 255, 0)   # GT green
    base[pr] = (0, 0, 255)   # Pred red
    cv2.imwrite(str(out_path), base)


@torch.no_grad()
def evaluate(model, loader, dice_metric, device):
    model.eval()
    dice_metric.reset()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()   # (B, 1, H, W)
        yb_long = yb.long()            # (B, 1, H, W)
        dice_metric(y_pred=preds, y=yb_long)
    return float(dice_metric.aggregate().item())

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    pin_memory = device.startswith("cuda")

    # Ensure output dirs exist
    args.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    args.qual_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(args.img_dir, args.msk_dir)
    train_pairs, val_pairs = train_test_split(pairs, test_size=0.2, random_state=args.seed)

    train_ds = SliceSegDataset(train_pairs, resize=args.resize, neg_ratio=args.neg_ratio, seed=args.seed)

    # For validation, include ALL negatives by setting huge neg_ratio (clamped)
    val_ds = SliceSegDataset(val_pairs, resize=args.resize, neg_ratio=1e9, seed=args.seed)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory
    )

    model = UNet(
        spatial_dims=2,
        in_channels=1,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)

    loss_fn = DiceCELoss(sigmoid=True, squared_pred=True, reduction="mean")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    best_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train() 
        running = 0.0

        for xb, yb in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            running += loss.item()

        val_dice = evaluate(model, val_loader, dice_metric, device)
        print(f"epoch {epoch} | train loss {running / max(len(train_loader), 1):.4f} | val dice {val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), args.ckpt_path)
            print(f"  saved best -> {args.ckpt_path}")

    # Qualitative overlays
    model.load_state_dict(torch.load(args.ckpt_path, map_location="cpu"))
    model.to(device).eval()

    n = min(args.num_qual, len(val_ds))
    for i in range(n):
        x, y = val_ds[i]
        xb = x[None].to(device)
        with torch.no_grad():
            pr = torch.sigmoid(model(xb))[0, 0].cpu().numpy()

        out = args.qual_dir / f"qual_{i:02d}.png"
        save_overlay(x[0].numpy(), y[0].numpy(), pr, out)

    print("Done.")
    print("Best checkpoint:", args.ckpt_path)
    print("Qualitative overlays:", args.qual_dir)


if __name__ == "__main__":
    main()
