"""追跡結果の定量指標を算出する。

GT不要の代理指標 (track_log.csv から):
  present_ratio     : マスクが存在したフレーム割合 (1.0=最後まで何か追えた)
  frames_until_lost : 最初に見失うまでのフレーム数 (-1=最後まで保持)
  max_centroid_jump : 重心の最大移動量(px)。大きいとID乗り換え/飛びの疑い

スパースGTがあれば IoU も算出:
  outputs/<clip>/gt/<frame>.png (白=対象) を置くと、対応フレームで mean IoU を計算。

使い方:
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
    ap.add_argument("--tag", default="", help="outputs/<clip>_<tag>/ を評価する (モデル比較用)")
    args = ap.parse_args()
    out_dir = f"outputs/{args.clip}" + (f"_{args.tag}" if args.tag else "")

    log = f"{out_dir}/track_log.csv"
    if not os.path.exists(log):
        raise SystemExit(f"track_log.csv がありません: {log}\n  先に track.py を実行してください。")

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

    # --- スパースGTがあれば IoU ---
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
