"""Track one specific object through a clip with SAM2 and save masks + a log.

Prompt for the initial frame (one of):
  --box x0 y0 x1 y1                rectangle around the target
  --points "x,y,1 x,y,0"           points (1 = target, 0 = background)
  data/prompts/<clip>.json         {"box": [...]} or {"points": [[x,y,1], ...]}
If no prompt is given, frame0 is saved to outputs/<clip>/frame0.jpg (for picking
coordinates) and the script exits.

Usage:
  uv run python scripts/track.py --clip A_baseline                       # first: check coordinates
  uv run python scripts/track.py --clip A_baseline --box 320 180 520 400 # run tracking
  uv run python scripts/track.py --clip A_baseline --model tiny ...      # lightweight model

Output: outputs/<clip>/masks/00000.png ..., track_log.csv, prompt.json
"""
import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor

MODELS = {
    "tiny":      ("configs/sam2.1/sam2.1_hiera_t.yaml",  "checkpoints/sam2.1_hiera_tiny.pt"),
    "small":     ("configs/sam2.1/sam2.1_hiera_s.yaml",  "checkpoints/sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "checkpoints/sam2.1_hiera_base_plus.pt"),
    "large":     ("configs/sam2.1/sam2.1_hiera_l.yaml",  "checkpoints/sam2.1_hiera_large.pt"),
}


def parse_points(s):
    pts, labs = [], []
    for tok in s.split():
        x, y, lab = tok.split(",")
        pts.append([float(x), float(y)])
        labs.append(int(lab))
    return np.array(pts, np.float32), np.array(labs, np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--model", default="large", choices=list(MODELS))
    ap.add_argument("--box", type=float, nargs=4, default=None, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--points", default=None, help='"x,y,1 x,y,0" (1 = target, 0 = background)')
    ap.add_argument("--obj-id", type=int, default=1)
    ap.add_argument("--prompt-frame", type=int, default=None,
                    help="frame index to place the prompt on (default: 'frame' in prompts/<clip>.json, else 0). Tracking starts from this frame.")
    ap.add_argument("--tag", default="", help="write outputs to outputs/<clip>_<tag>/ (for model comparison)")
    ap.add_argument("--offload-state", action="store_true", help="offload inference state to CPU when VRAM runs out on long clips")
    args = ap.parse_args()

    frames_dir = f"data/frames/{args.clip}"
    frames = sorted(glob.glob(f"{frames_dir}/*.jpg"))
    if not frames:
        sys.exit(f"No frames found: {frames_dir}\n  Run extract_frames.py first.")
    out_dir = f"outputs/{args.clip}" + (f"_{args.tag}" if args.tag else "")
    os.makedirs(out_dir, exist_ok=True)

    # --- resolve prompt ---
    box = np.array(args.box, np.float32) if args.box else None
    pts = labs = None
    if args.points:
        pts, labs = parse_points(args.points)
    pj = f"data/prompts/{args.clip}.json"
    prompt_frame = args.prompt_frame
    if box is None and pts is None and os.path.exists(pj):
        d = json.load(open(pj))
        if d.get("box"):
            box = np.array(d["box"], np.float32)
        elif d.get("points"):
            pts = np.array([p[:2] for p in d["points"]], np.float32)
            labs = np.array([p[2] for p in d["points"]], np.int32)
        if prompt_frame is None:
            prompt_frame = d.get("frame")
    prompt_frame = prompt_frame or 0
    if box is None and pts is None:
        img0 = cv2.imread(frames[0])
        cv2.imwrite(f"{out_dir}/frame0.jpg", img0)
        h, w = img0.shape[:2]
        sys.exit(
            f"No prompt given. Pick target coordinates on {out_dir}/frame0.jpg (size {w}x{h}) and rerun with\n"
            f'  --box x0 y0 x1 y1  or  --points "x,y,1".'
        )

    cfg, ckpt = MODELS[args.model]
    if not os.path.exists(ckpt):
        sys.exit(f"Checkpoint not found: {ckpt}\n  Fetch it with external/sam2/checkpoints/download_ckpts.sh or similar.")

    predictor = build_sam2_video_predictor(cfg, ckpt, device="cuda")
    masks_dir = f"{out_dir}/masks"
    os.makedirs(masks_dir, exist_ok=True)
    for f in glob.glob(f"{masks_dir}/*.png"):
        os.remove(f)

    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(
            video_path=frames_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=args.offload_state,
        )
        if box is not None:
            predictor.add_new_points_or_box(state, frame_idx=prompt_frame, obj_id=args.obj_id, box=box)
        else:
            predictor.add_new_points_or_box(state, frame_idx=prompt_frame, obj_id=args.obj_id, points=pts, labels=labs)

        for fidx, obj_ids, logits in predictor.propagate_in_video(state):
            i = list(obj_ids).index(args.obj_id)
            m = (logits[i] > 0.0).cpu().numpy().squeeze().astype(np.uint8)
            cv2.imwrite(f"{masks_dir}/{fidx:05d}.png", m * 255)
            area = int(m.sum())
            if area > 0:
                ys, xs = np.nonzero(m)
                cx, cy = float(xs.mean()), float(ys.mean())
            else:
                cx = cy = -1.0
            rows.append((fidx, area, int(area > 0), cx, cy))

    with open(f"{out_dir}/track_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "area_px", "present", "cx", "cy"])
        w.writerows(rows)
    json.dump(
        {
            "model": args.model,
            "frame": prompt_frame,
            "box": box.tolist() if box is not None else None,
            "points": ([[*p, int(l)] for p, l in zip(pts.tolist(), labs.tolist())] if pts is not None else None),
        },
        open(f"{out_dir}/prompt.json", "w"),
        ensure_ascii=False,
        indent=2,
    )
    present = sum(r[2] for r in rows)
    print(f"OK: {len(rows)} frames, present {present}/{len(rows)} ({args.model}) -> {out_dir}")


if __name__ == "__main__":
    main()
