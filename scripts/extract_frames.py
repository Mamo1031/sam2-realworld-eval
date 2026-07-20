"""Video -> JPEG frame sequence (for the SAM2 video predictor).

Usage:
  uv run python scripts/extract_frames.py --clip A_baseline
  uv run python scripts/extract_frames.py --clip E_fastmotion --fps 15 --max-size 1024
  uv run python scripts/extract_frames.py --video path/to.mov --clip myclip

Output: data/frames/<clip>/00000.jpg ...
"""
import argparse
import glob
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="clip ID (= data/raw/<clip>.mp4, output data/frames/<clip>/)")
    ap.add_argument("--video", default=None, help="video path (default: data/raw/<clip>.mp4)")
    ap.add_argument("--fps", type=float, default=None, help="extraction fps (default: keep source fps)")
    ap.add_argument("--max-size", type=int, default=1024, help="cap on the longer side in px (0 disables; SAM2 uses 1024 internally)")
    args = ap.parse_args()

    video = args.video or f"data/raw/{args.clip}.mp4"
    if not os.path.exists(video):
        # also look for mov/MOV
        for ext in (".mov", ".MOV", ".mp4"):
            cand = f"data/raw/{args.clip}{ext}"
            if os.path.exists(cand):
                video = cand
                break
    if not os.path.exists(video):
        sys.exit(f"Video not found: {video}\n  Place it under data/raw/ or pass --video.")

    out = f"data/frames/{args.clip}"
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(f"{out}/*.jpg"):
        os.remove(f)

    vf = []
    if args.fps:
        vf.append(f"fps={args.fps}")
    if args.max_size and args.max_size > 0:
        m = args.max_size
        # cap the longer side at m, keep aspect ratio, never upscale
        vf.append(f"scale='min({m},iw)':'min({m},ih)':force_original_aspect_ratio=decrease")

    cmd = ["ffmpeg", "-y", "-i", video]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-q:v", "2", "-start_number", "0", f"{out}/%05d.jpg"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    n = len(glob.glob(f"{out}/*.jpg"))
    if n == 0:
        sys.exit(f"No frames were extracted. Check the video: {video}")
    print(f"OK: {n} frames -> {out}")


if __name__ == "__main__":
    main()
