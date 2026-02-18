#!/usr/bin/env python3
from pathlib import Path
import cv2
import numpy as np


def main():
    in_dir = Path("results/gradcam/best")
    out_dir = Path("results/slide_top4")
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(in_dir.glob("*.png"))

    if len(images) < 4:
        print(f"Need at least 4 images in {in_dir}, found {len(images)}.")
        return

    imgs = []
    for p in images[:4]:
        img = cv2.imread(str(p))
        if img is not None:
            imgs.append(img)

    if len(imgs) < 4:
        print("Some images could not be loaded.")
        return

    # Resize all to same size
    h, w = imgs[0].shape[:2]
    imgs = [cv2.resize(im, (w, h)) for im in imgs]

    top = np.hstack((imgs[0], imgs[1]))
    bottom = np.hstack((imgs[2], imgs[3]))
    grid = np.vstack((top, bottom))

    out_path = out_dir / "top4_gradcam.png"
    cv2.imwrite(str(out_path), grid)

    print("Saved top4 slide image to:", out_path)


if __name__ == "__main__":
    main()


