# sam2-realworld-eval

**SAM2（動画オブジェクト追跡）** を、**自撮りの実世界データ**で批判的に評価するリポジトリ。室内の特定物体（個体）を追跡し、失敗モードを1条件ずつ分離した5クリップで成功/失敗の境界を検証する。

## セットアップ（uv管理）

```bash
uv sync                                   # Python3.12 + torch2.5.1(cu121) など
git clone --depth 1 https://github.com/facebookresearch/sam2.git external/sam2   # 済みなら不要
SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation -e ./external/sam2
# checkpoints/ に sam2.1_hiera_{tiny,large}.pt を配置済み
```

> driver 535 のため PyTorch は **cu121**（cu124はdriver≥550で不可）。`SAM2_BUILD_CUDA=0` はオプションのCUDA後処理拡張をスキップ（結果に影響なし）。

## ワークフロー（1クリップ）

```bash
CLIP=A_baseline
# 1. data/raw/<clip>.mp4 に動画を置く（命名は data/raw/README.md）
uv run python scripts/extract_frames.py --clip $CLIP            # 2. 動画→フレーム
uv run python scripts/track.py          --clip $CLIP            # 3. frame0.jpg 出力(座標確認)
uv run python scripts/track.py          --clip $CLIP --box 320 180 520 400   # 4. 追跡
uv run python scripts/make_overlay.py   --clip $CLIP            # 5. overlay.mp4
uv run python scripts/eval.py           --clip $CLIP            # 6. 指標
```

出力: `outputs/<clip>/`（`masks/`, `overlay.mp4`, `track_log.csv`, `prompt.json`）

- **プロンプト**: `--box x0 y0 x1 y1` / `--points "x,y,1 x,y,0"`（1=対象,0=背景）/ `data/prompts/<clip>.json`
- **モデル**: `--model large`（既定・高品質）/ `tiny`（高速・アブレーション用）
- **長尺でVRAM不足**: `track.py --offload-state`、または `extract_frames.py --fps 10 --max-size 1024`

## 評価指標（eval.py）

- `present_ratio` … マスクが存在したフレーム割合
- `frames_until_lost` … 最初に見失うまでのフレーム数（-1=最後まで保持）
- `max_centroid_jump` … 重心の最大移動量(px)。大きいとID乗り換え/飛びの疑い
- スパースGT（`outputs/<clip>/gt/<frame>.png`）を置けば **mean IoU** も算出

## 撮影プロトコル

`data/raw/README.md` の **5本（A・B1・D・E・F）**（成功例＋代表的な失敗4モード）に従う。

## 結果

評価レポート（実験結果・失敗分析・アブレーション）は [`report/report.pdf`](report/report.md) を参照。主な結論：

- 短時間の完全遮蔽・類似物体の交差には予想以上に頑健（正しくLOST→再同定、ID乗り換えなし）
- 強いモーションブラー下では壁のブラー痕を「対象」として追跡する（tiny/large 共通＝容量非依存）
- 細い構造への正例点プロンプトは床側に解釈されうる（負例点/ボックスで修復可能）
- present 系の代理指標は上記の真の失敗をどちらも検出できない——目視検証と面積プロファイルが不可欠
