"""動画 -> JPEGフレーム列 (SAM2 video predictor 用)。

使い方:
  uv run python scripts/extract_frames.py --clip A_baseline
  uv run python scripts/extract_frames.py --clip E_fastmotion --fps 15 --max-size 1024
  uv run python scripts/extract_frames.py --video path/to.mov --clip myclip

出力: data/frames/<clip>/00000.jpg ...
"""
import argparse
import glob
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="クリップID (= data/raw/<clip>.mp4, 出力 data/frames/<clip>/)")
    ap.add_argument("--video", default=None, help="動画パス (省略時 data/raw/<clip>.mp4)")
    ap.add_argument("--fps", type=float, default=None, help="抽出fps (省略=元のfpsのまま)")
    ap.add_argument("--max-size", type=int, default=1024, help="長辺の最大px (0で無効, SAM2内部は1024)")
    args = ap.parse_args()

    video = args.video or f"data/raw/{args.clip}.mp4"
    if not os.path.exists(video):
        # mov/MOV も探す
        for ext in (".mov", ".MOV", ".mp4"):
            cand = f"data/raw/{args.clip}{ext}"
            if os.path.exists(cand):
                video = cand
                break
    if not os.path.exists(video):
        sys.exit(f"動画が見つかりません: {video}\n  data/raw/ に置くか、--video で指定してください。")

    out = f"data/frames/{args.clip}"
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(f"{out}/*.jpg"):
        os.remove(f)

    vf = []
    if args.fps:
        vf.append(f"fps={args.fps}")
    if args.max_size and args.max_size > 0:
        m = args.max_size
        # 長辺をmにキャップ・アスペクト維持・拡大はしない
        vf.append(f"scale='min({m},iw)':'min({m},ih)':force_original_aspect_ratio=decrease")

    cmd = ["ffmpeg", "-y", "-i", video]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-q:v", "2", "-start_number", "0", f"{out}/%05d.jpg"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    n = len(glob.glob(f"{out}/*.jpg"))
    if n == 0:
        sys.exit(f"フレームが0枚でした。動画を確認してください: {video}")
    print(f"OK: {n} frames -> {out}")


if __name__ == "__main__":
    main()
