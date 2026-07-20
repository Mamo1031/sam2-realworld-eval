"""Compute quantitative tracking metrics.

GT-free proxy metrics (from track_log.csv):
  present_ratio     : fraction of frames with a non-empty mask (1.0 = something was tracked to the end)
  frames_until_lost : frame index of the first lost frame (-1 = never lost)
  max_centroid_jump : max centroid displacement between consecutive mask frames (px);
                      large values hint at ID switches / jumps

If sparse GT exists, mean IoU is also computed:
  put outputs/<clip>/gt/<frame>.png (white = target) and IoU is evaluated on those frames.

Usage:
  uv run python scripts/eval.py --clip A_baseline
"""
import argparse
import csv
import glob
import math
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--tag", default="", help="evaluate outputs/<clip>_<tag>/ (for model comparison)")
    args = ap.parse_args()
    out_dir = f"outputs/{args.clip}" + (f"_{args.tag}" if args.tag else "")

    log = f"{out_dir}/track_log.csv"
    if not os.path.exists(log):
        raise SystemExit(f"track_log.csv not found: {log}\n  Run track.py first.")

    rows = list(csv.DictReader(open(log)))
    n = len(rows)
    present = [int(r["present"]) for r in rows]
    present_ratio = sum(present) / n if n else 0.0

    frames_until_lost = -1
    for r in rows:
        if int(r["present"]) == 0:
            frames_until_lost = int(r["frame"])
            break

    max_jump = 0.0
    prev = None
    for r in rows:
        if int(r["present"]) == 1:
            c = (float(r["cx"]), float(r["cy"]))
            if prev is not None:
                max_jump = max(max_jump, math.hypot(c[0] - prev[0], c[1] - prev[1]))
            prev = c

    print(f"[{args.clip}] frames={n}")
    print(f"  present_ratio     : {present_ratio:.3f}")
    print(f"  frames_until_lost : {frames_until_lost}")
    print(f"  max_centroid_jump : {max_jump:.1f} px")

    # --- mean IoU over sparse GT, if provided ---
    gt_files = sorted(glob.glob(f"{out_dir}/gt/*.png"))
    if gt_files:
        ious = []
        for g in gt_files:
            idx = int(os.path.splitext(os.path.basename(g))[0])
            pred_path = f"{out_dir}/masks/{idx:05d}.png"
            if not os.path.exists(pred_path):
                continue
            gt = cv2.imread(g, cv2.IMREAD_GRAYSCALE) > 127
            pr = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE) > 127
            inter = np.logical_and(gt, pr).sum()
            union = np.logical_or(gt, pr).sum()
            ious.append(inter / max(union, 1))
        if ious:
            print(f"  mean IoU (GT={len(ious)}): {np.mean(ious):.3f}")


if __name__ == "__main__":
    main()
