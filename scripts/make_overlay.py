"""Render an overlay video from data/frames/<clip> and outputs/<clip>/masks.
Frames with an empty mask (= target lost) get a red border + "LOST" label.

Usage:
  uv run python scripts/make_overlay.py --clip A_baseline --fps 24

Output: outputs/<clip>/overlay.mp4
"""
import argparse
import glob
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tag", default="", help="use outputs/<clip>_<tag>/ (for model comparison)")
    args = ap.parse_args()

    frames = sorted(glob.glob(f"data/frames/{args.clip}/*.jpg"))
    if not frames:
        raise SystemExit(f"No frames found: data/frames/{args.clip}")
    out_dir = f"outputs/{args.clip}" + (f"_{args.tag}" if args.tag else "")
    masks_dir = f"{out_dir}/masks"
    h, w = cv2.imread(frames[0]).shape[:2]

    out_path = f"{out_dir}/overlay.mp4"
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    color = np.array([0, 0, 255], np.uint8)  # BGR: red

    for i, fp in enumerate(frames):
        img = cv2.imread(fp)
        mp = f"{masks_dir}/{i:05d}.png"
        if os.path.exists(mp):
            m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
            if m.any():
                img[m] = (img[m] * (1 - args.alpha) + color * args.alpha).astype(np.uint8)
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cnts, -1, (0, 255, 255), 2)
            else:
                cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
                cv2.putText(img, "LOST", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        vw.write(img)
    vw.release()
    print(f"OK -> {out_path}")


if __name__ == "__main__":
    main()
