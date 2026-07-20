# sam2-realworld-eval

A critical evaluation of **SAM2 (video object tracking)** on **self-captured real-world data**. A specific personal object is tracked indoors across 5 clips, each isolating a single failure-inducing condition, to probe where tracking succeeds and where it breaks.

## Setup (managed with uv)

```bash
uv sync                                   # Python 3.12 + torch 2.5.1 (cu121) etc.
git clone --depth 1 https://github.com/facebookresearch/sam2.git external/sam2   # skip if already cloned
SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation -e ./external/sam2
# place sam2.1_hiera_{tiny,large}.pt under checkpoints/
```

> PyTorch uses **cu121** because of driver 535 (cu124 requires driver >= 550). `SAM2_BUILD_CUDA=0` skips the optional CUDA post-processing extension (no effect on results).

## Workflow (one clip)

```bash
CLIP=A_baseline
# 1. put the video at data/raw/<clip>.mp4 (naming: see data/raw/README.md)
uv run python scripts/extract_frames.py --clip $CLIP            # 2. video -> frames
uv run python scripts/track.py          --clip $CLIP            # 3. writes frame0.jpg (pick coordinates)
uv run python scripts/track.py          --clip $CLIP --box 320 180 520 400   # 4. track
uv run python scripts/make_overlay.py   --clip $CLIP            # 5. overlay.mp4
uv run python scripts/eval.py           --clip $CLIP            # 6. metrics
```

Output: `outputs/<clip>/` (`masks/`, `overlay.mp4`, `track_log.csv`, `prompt.json`)

- **Prompts**: `--box x0 y0 x1 y1` / `--points "x,y,1 x,y,0"` (1 = target, 0 = background) / `data/prompts/<clip>.json`
- **Models**: `--model large` (default, high quality) / `tiny` (fast, for ablations)
- **Long clips / low VRAM**: `track.py --offload-state`, or `extract_frames.py --fps 10 --max-size 1024`

## Metrics (eval.py)

- `present_ratio` … fraction of frames with a non-empty mask
- `frames_until_lost` … frame index of the first lost frame (-1 = never lost)
- `max_centroid_jump` … max centroid displacement (px); large values hint at ID switches / jumps
- with sparse GT (`outputs/<clip>/gt/<frame>.png`), **mean IoU** is also reported

## Capture protocol

Follow the **5 clips (A, B1, D, E, F)** in `data/raw/README.md` (one success case + four representative failure modes).

## Results

See [`report/report.md`](report/report.md) for the full evaluation report (experiments, failure analysis, ablation). Key conclusions:

- Surprisingly robust to brief full occlusion and crossings by a look-alike object (correct LOST -> re-identification, no ID switch)
- Under strong motion blur it confidently tracks the blur smear on the wall as the "target" (identical for tiny and large = not a capacity issue)
- Positive-point prompts on thin structures can be resolved to the floor instead (fixable with negative points or a box prompt)
- Presence-based proxy metrics detect neither of the two real failures — visual verification and mask-area profiles are indispensable
