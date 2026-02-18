#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import cv2


def parse_args():
    p = argparse.ArgumentParser(description="Resize slide_top4 PNGs to a fixed slide-friendly size.")
    p.add_argument("--in_dir", type=Path, default=Path("results/slide_top4"))
    p.add_argument("--out_dir", type=Path, default=Path("results/slide_top4_ready"))
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(args.in_dir.glob("*.png"))
    print("IN DIR:", args.in_dir.resolve())
    print("FOUND PNGs:", len(files))

    if not files:
        print("No PNGs found. Did you run scripts/make_slide_top4.py first?")
        return

    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            print("Could not read:", p)
            continue
        resized = cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_AREA)
        out = args.out_dir / p.name
        cv2.imwrite(str(out), resized)

    print("Saved slide-ready images to:", args.out_dir.resolve())


if __name__ == "__main__":
    main()
