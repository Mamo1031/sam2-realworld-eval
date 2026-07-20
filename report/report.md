---
title: "A Critical Real-World Evaluation of SAM 2: Video Tracking of a Specific Object Indoors"
subtitle: "Code & data: https://github.com/Mamo1031/sam2-realworld-eval"
author: "Mamoru Ota"
date: "July 20, 2026"
documentclass: article
geometry: "a4paper, margin=23mm"
fontsize: 11pt
toc: true
numbersections: true
---

\newpage

# The method under evaluation: SAM 2

## Overview

This report evaluates **SAM 2 (Segment Anything Model 2)** [Ravi et al., 2024], released by Meta AI in 2024. SAM 2 extends SAM — which established promptable segmentation for still images — to video: given a point, box, or mask prompt on any frame of a video, it segments and tracks that object across the entire video (Promptable Visual Segmentation). It was trained on SA-V, a large-scale dataset of about 51K videos with 35.5M masks, and achieved state-of-the-art zero-shot video object segmentation (VOS) at the time of release.

## Architectural essentials

The essential difference from image-only SAM is the **streaming memory mechanism**:

- **Image encoder (Hiera)**: processes each frame once, in streaming fashion (internal resolution caps the longer side at 1024 px).
- **Memory bank and memory attention**: predictions from the most recent $N$ frames and the features of prompted frames are kept in a FIFO queue; the current frame's features cross-attend to them before reaching the mask decoder. This lets the model re-identify the target based on "how it looked before."
- **Occlusion head**: explicitly predicts the possibility that the target is **absent** from the current frame. Being able to output "absent" instead of forcing a mask during occlusion is an important differentiator over prior VOS methods.

## Why these capabilities were chosen for evaluation

Testing single-image segmentation (the part inherited from SAM) would amount to a replication study. This evaluation instead probes SAM 2's **differentiating capabilities themselves** — memory-based tracking, re-identification after occlusion, and the interpretation of ambiguous prompts — on self-captured data designed to isolate one failure mode at a time.

# Problem setting and data

## The real-world problem

The task is: **"keep tracking one specific personal object in video, indoors."** The envisioned applications are a home robot or an AR assistant that must follow *your* mug without losing it. This setting differs qualitatively from benchmarks (DAVIS / YouTube-VOS etc.):

- The target is a **specific instance**, not a category, and must be distinguished from **look-alike objects of the same kind**.
- Hand-held smartphone capture introduces motion blur and exposure variation at realistic levels.
- A clean initial frame suitable for prompting is not guaranteed.

## Data design: one clip = one condition

To keep failure causes separable, capture was designed so that **each clip varies exactly one failure-inducing condition** (5 clips total, landscape iPhone, 1920x1080 @ 29.97 fps, 5.7-12.5 s). The main target is a patterned white mug (shared across clips A/B/C/D); clip E uses a thin white cable instead. The background is a uniform white wall + wooden floor, under constant indoor lighting.

| Clip | Condition varied | Targeted failure mode | Length / frames |
|:---|:---|:---|:---|
| A (baseline) | bright, slow, no occlusion | (secure a success case) | 11.2s / 336f |
| B (brief occlusion) | full occlusion -> reappears at same spot | re-identification failure | 11.7s / 350f |
| C (similar objects) | same-pattern mug crosses near the target | ID switch | 12.5s / 374f |
| D (fast motion) | fast swings (strong blur) | tracking lag / loss | 5.7s / 171f |
| E (thin structure) | thin structure (cable) | mask boundary collapse | 11.3s / 338f |

File and directory names inside the repository keep the IDs from the original capture plan (`A_baseline`, `B1_occlusion_short`, `D_similar`, `E_fastmotion`, `F_thin`); they correspond to labels A-E in the order of the table above (the reproduction steps in §5.4 use these internal IDs).

Nine conditions were originally planned but were narrowed to five for time (long occlusion, lighting changes, scale changes, and out-of-frame exits are out of scope; see the limitations in §4.4).

## Metrics

Since no dense GT annotation was produced, GT-free proxy metrics are computed from the track log:

- **present_ratio**: fraction of frames with a non-empty output mask.
- **frames_until_lost**: frame index at which the mask first disappears (− = kept to the end).
- **max_centroid_jump**: maximum frame-to-frame displacement of the mask centroid (px). Large values hint at ID switches or jumps.

In addition, **the masks of every clip were verified visually**. As shown below, this visual verification proved decisive: two kinds of failure were found that the proxy metrics cannot detect at all.

# Experiments and results

## Pipeline

Videos are expanded into frame sequences with ffmpeg (longer side resized to 1024 px, matching SAM 2's internal resolution while reducing compute) and tracked with the SAM 2.1 video predictor (official `sam2` repository; checkpoints: tiny 149MB / large 857MB). Prompts are a box on the initial frame (A/B/C/D) or 3 positive points (E). Hardware: RTX 3060 (12GB), PyTorch 2.5.1+cu121.

![Prompts (green): from left, A (f0, box), D (f80, box), E (f0, 3 positive points)](figures/prompt_A.jpg){width=32%} ![ ](figures/prompt_E.jpg){width=32%} ![ ](figures/prompt_F.jpg){width=32%}

**The first obstacle caused by real-world data**: in clip D (fast motion) the target is not visible in frame 0 (an arm swings the mug into view, so the target first appears at frame 80). SAM 2's API allows prompting on any frame, but our initial pipeline assumed frame 0. A `--prompt-frame` option was added to handle this (§5). "A frame of promptable quality is not necessarily the first one" is a practical pitfall that never surfaces on benchmarks.

## Quantitative results

**large model:**

| Clip | frames | present_ratio | frames_until_lost | max_jump (px) | Visual verdict |
|:---|---:|---:|---:|---:|:---|
| A | 336 | 1.000 | − | 9.4 | OK — accurate throughout |
| B | 350 | 0.640 | 99 | 13.0 | OK — LOST during occlusion -> re-ID success |
| C | 374 | 0.944 | 135 | 142.0 | OK — ID kept (jump is a metric artifact) |
| D | 91 | 1.000 | − | 155.9 | FAIL — false mask on the wall at peak blur |
| E (3 positive pts) | 338 | 1.000 | − | 32.3 | FAIL — selects the **entire floor** |
| E (+3 negative pts) | 338 | 1.000 | − | 96.2 | OK — tracks the cable to the end |
| E (box) | 338 | 1.000 | − | 95.7 | OK — same as above |

**tiny model (ablation)**: on A/B/C/D the numbers are nearly identical to large (present_ratio and LOST intervals match exactly; max_jump within ±3 px), and visual inspection shows the same behavior and the same failures. The only qualitative difference is on E (thin structure) (§3.6).

![Presence timeline (large). B's LOST is correct behavior during occlusion, whereas E has present = 100% while tracking the wrong thing — illustrating the blind spot of presence-based metrics.](figures/fig_presence_timeline.png){width=95%}

## Per-clip results

### A (baseline): success (as expected)

Under favorable conditions the model works flawlessly. Even with fingers gripping the handle, the mask adheres accurately to the mug body + handle, and the maximum centroid jump is 9.4 px (consistent with the actual motion in the video). This serves as the control showing that failures in the other clips stem from the added conditions, not from a lack of basic capability.

![Clip A, f150: the mask stays accurate despite hand contact.](figures/A_f150_success.jpg){width=60%}

### B (brief occlusion): re-identification succeeds (contrary to expectation)

The mug was fully occluded twice with an iPad case (f99-188, ~3 s; f252-287, ~1.2 s). SAM 2 **outputs no mask during occlusion** (the occlusion head doing its job) and **re-identifies the target immediately at the same spot** once it is re-exposed. The centroid jump on recovery is at most 13 px, with no drift onto a wrong object. The raw number present_ratio = 0.640 looks like "40% failure," but the actual behavior is textbook-correct.

![B: f98 just before occlusion (a residual sliver of mask) -> f120 fully occluded (correctly LOST) -> f189 re-identified the moment it is re-exposed.](figures/B1_f098_occluding.jpg){width=32%} ![ ](figures/B1_f120_lost.jpg){width=32%} ![ ](figures/B1_f189_reid.jpg){width=32%}

### C (similar objects): no ID switch — the memory mechanism proves robust

A mug with the same pattern (different size) crossed in front of the target twice, fully hiding it. max_centroid_jump = 142 px superficially suggests an ID switch, but frame inspection leads to the opposite conclusion:

1. During the crossing (f135-146): the target is fully hidden and the mask correctly disappears.
2. f147-150: the mask captures **only the few-pixel edge of the target peeking out from behind** the look-alike (the sliver in the middle figure below).
3. f160: once the two separate, the mask fully returns to **the correct, original target**. It never latched onto the impostor (in both crossings, and likewise with tiny).

The 142 px jump is the centroid moving from "sliver" to "full mask" — a **metric artifact**. It illustrates the danger of using max_centroid_jump as an ID-switch detector.

![C: f134 just before the crossing -> f147 only the protruding edge of the true target is captured (sliver) -> f160 full recovery onto the correct target.](figures/D_f134_crossing.jpg){width=32%} ![ ](figures/D_f147_sliver.jpg){width=32%} ![ ](figures/D_f160_recovered.jpg){width=32%}

### D (fast motion): "never lost" but "not right either" — the most instructive failure

The mug was swung rapidly from edge to edge. The expected failure was "tracking lag / loss," but what actually happens is more insidious:

- Around the turning points of the swing (deceleration), tracking is accurate (f80, f165).
- **At peak speed, the mask latches onto the motion-blur haze left on the wall** (f94, f146). The blurred, semi-transparent "afterimage" of the mug covers a wide area of the wall, and SAM 2 outputs a large mask over it as the target.
- As a result present_ratio = 1.000 — **a complete success according to the metric**. The mask-area profile (below) shows the dip at f90 (down to 2,290 px) and abnormal inflation during the false masks; the area profile was the only quantitative signal of this failure.

![Mask-area profile of clip D. After nearly vanishing at f90, the "recovered" area is actually the blur smear on the wall.](figures/fig_E_area.png){width=90%}

![D: f80 prompt (accurate) -> f94 false mask on the wall haze -> f146 large mask stuck to the blur smear -> f165 correct again after deceleration.](figures/E_f080_prompt.jpg){width=24%} ![ ](figures/E_f094_wallblob.jpg){width=24%} ![ ](figures/E_f146_blursmear.jpg){width=24%} ![ ](figures/E_f165_recovered.jpg){width=24%}

### E (thin structure): prompt-interpretation failure — tracking an entirely wrong object at present = 100%

Given 3 positive points on a white cable lying on the floor, the large model segments **the entire floor rather than the cable** (the region with the cable carved out as a hole, ~150K px) and tracks it for all 338 frames. present_ratio is 1.000: **the proxy metrics cannot detect this complete failure.**

The cause appears to lie in ambiguity resolution. A point prompt means "the object containing this point," but for a structure a few pixels wide, both "the cable" and "the floor the cable lies on" are valid readings. SAM-family models resolve this ambiguity via confidence over multi-mask outputs, and here the large, coherent region (the floor) won.

### Repairing E, and the comparison with tiny

Two engineering workarounds were tested. Both **work completely**:

| Variant | Initial mask | Mean area | Outcome |
|:---|:---|---:|:---|
| 3 positive pts (large) | entire floor | 149,118 px | FAIL — wrong object throughout |
| 3 positive + 3 negative pts (large) | cable | ~8,600 px | OK — correct throughout |
| box (large) | cable | ~8,800 px | OK — correct throughout |
| 3 positive pts (tiny) | cable + floor fragments | 10,313 px | partial — partial, fragmented |

Interestingly, **the interpretation of the same 3-point prompt inverts qualitatively with model size**: large produces a "coherent but entirely wrong" floor mask, while tiny produces a "closer to the target but fragmented" one. Bigger is not always better — on ambiguous input, the larger model errs *with confidence*.

![E (thin structure): 3 positive points alone (large) select the floor (left). Adding 3 negative points yields correct cable tracking throughout (middle f0, right f250).](figures/F_f000_floorfail.jpg){width=32%} ![ ](figures/Ffix_f000_ok.jpg){width=32%} ![ ](figures/Ffix_f250_ok.jpg){width=32%}

Even after the repair, the mask boundary retains jaggedness and a few pixels of dilation. Since masks are decoded from low resolution at an internal resolution of 1024 px, boundary precision on structures a few pixels wide has an inherent limit (the originally anticipated "boundary collapse" was confirmed in this partial form).

## tiny vs. large ablation summary

| Aspect | Result |
|:---|:---|
| Metrics on A/B/C/D | near-exact match (down to identical LOST intervals) |
| D's wall-blur false mask | **identical failure with tiny** -> algorithmic, not capacity-related |
| C's ID persistence | kept by both models -> memory robustness is size-independent |
| E's prompt interpretation | qualitative inversion (large: floor / tiny: fragmented cable) |

That tracking behavior itself barely depends on model size suggests that in practice the 6x-smaller tiny model suffices in many settings.

# Discussion

## Classifying the failures: data-quality vs. algorithmic-assumption

**D (blur false-mask) — has both ingredients, but is essentially a broken algorithmic assumption.**
Motion blur itself is a data-quality issue, mitigable by shutter-priority capture or 60 fps recording (a data-side workaround). But the facts that tiny and large fail identically, and that the model confidently emits a large mask over *a plausibly-looking blur haze*, follow from an algorithmic assumption: SAM 2's memory matching is **appearance-based and has no notion of physical objecthood** (a wall is not a mug). The occlusion head can detect "not visible," but not "what is visible is an impostor."

**E (floor mis-selection) — purely algorithmic (prompt design).**
The data here is static, blur-free, high quality. The failure stems from ambiguity resolution in prompting; indeed it was fully repaired on the very same data just by adding negative points. Note, however, that this presumes a user who can see the failure and correct it interactively — an assumption that does not hold in fully automated pipelines.

**B/C (occlusion, similar objects) — robustness confirmed.**
Neither of the anticipated failures ("re-identification failure," "ID switch") occurred. The design decision to keep the prompted frame's appearance permanently in the memory bank works well against brief occlusion and look-alike crossings. As noted in §4.4, this conclusion is limited to the conditions of this data (few-second occlusions, same-pattern but different-size look-alike, static camera).

## The blind spot of proxy metrics — the most generalizable finding of this evaluation

The GT-free proxy metrics detected **neither** of the two real failures (D and E — both scored present_ratio = 1.000), while assigning the lowest score (0.640) to the *correct* behavior (B's LOST during occlusion). max_centroid_jump also produced a false positive on C. In summary:

- Presence-based metrics only measure "something kept being masked" — **with no guarantee it is the right object**.
- The mask-area time series is useful as an anomaly signal (D's dip and inflation, and E's off-by-an-order-of-magnitude 150K px are all detectable as anomalies).
- **IoU checks against even a handful of GT frames, or human visual verification, are indispensable.** Fully automated evaluation numbers must not be trusted on their own.

## Proposed workarounds and improvements

**Operations (data side)**: (1) Require 60 fps / fast-shutter capture for fast objects. (2) Do not default the prompt to the first frame; choose a frame where the target is clear (handled here via `--prompt-frame`).

**Prompt design**: (3) For thin or small targets, never use positive points alone; always add negative points or a box. (4) Immediately after prompting, compare the initial mask area against the expected object size and warn on an order-of-magnitude mismatch (E's failure was detectable at frame 0 as a 160K px area).

**Algorithm side (improvements)**: (5) Layer anomaly detection over the mask-area and centroid-velocity time series, prompting re-annotation when triggered. (6) More conservative confidence calibration that suppresses mask output when the memory-matching score is low (as in D's blur interval).

## Limitations of this evaluation

- Only 5 conditions; long occlusion, abrupt lighting changes, out-of-frame exits, and extreme scale changes remain untested (conditions C/G/H/I of the original plan were dropped for time).
- The look-alike in C shares the pattern but differs in size. A truly identical twin object might still induce an ID switch.
- Single environment (same room, same floor and wall); outdoor and cluttered scenes untested.
- Without dense GT there are no IoU-style scores; mask-quality assessment relies on visual inspection and area profiles.
- Tracking in D covers only 91 frames (from the target's first appearance at f80).

# Implementation details and modifications

## Environment

A `uv`-managed Python 3.12 environment. PyTorch 2.5.1 + CUDA 12.1 (RTX 3060, 12GB; cu121 chosen because of the 535-series driver). `facebookresearch/sam2` installed editable with the CUDA extension disabled (`SAM2_BUILD_CUDA=0`); this triggers a warning that the mask hole-filling post-process (`fill_holes_in_mask_scores`) is skipped, which per the official documentation has no practical effect on results. Checkpoints: sam2.1_hiera_tiny (149MB) and sam2.1_hiera_large (857MB).

## Pipeline (all scripts written for this project)

| Script | Function |
|:---|:---|
| `extract_frames.py` | ffmpeg video -> JPEG frames (longer side capped at 1024 px, optional fps) |
| `track.py` | prompt resolution -> `build_sam2_video_predictor` -> full propagation -> mask PNGs + track_log.csv |
| `eval.py` | present_ratio / frames_until_lost / max_centroid_jump (IoU when sparse GT exists) |
| `make_overlay.py` | verification video with mask overlay (LOST frames flagged with a red border) |

Prompts are stored declaratively in `data/prompts/<clip>.json` (format: `{"frame": 80, "box": [...]}`), ensuring reproducibility; the prompt actually used at runtime is also recorded to `outputs/<clip>/prompt.json`.

## Modifications made for real-world data

1. **`--prompt-frame` (track.py)**: allows the prompt to be placed on an arbitrary frame. It became necessary because the target of clip D does not exist in frame 0 — a concrete case of the benchmark-style assumption "a clean target is visible in the first frame" breaking on real data.
2. **`--tag` (track.py / eval.py / make_overlay.py)**: redirects outputs to `outputs/<clip>_<tag>/`, letting the tiny ablation and the E repair experiments (`fixneg` / `fixbox`) coexist without overwriting.
3. **Negative-point prompt for E**: the 3-positive + 3-negative (on the floor) combination repaired the floor mis-selection (§3.6).

## Reproduction

The complete code, scripts, and prompt definitions are available at https://github.com/Mamo1031/sam2-realworld-eval.

```
uv run python scripts/extract_frames.py --clip A_baseline
uv run python scripts/track.py --clip A_baseline --model large
uv run python scripts/eval.py  --clip A_baseline
uv run python scripts/make_overlay.py --clip A_baseline --fps 30
# ablation example
uv run python scripts/track.py --clip F_thin --model large --tag fixneg \
    --points "405,515,1 640,415,1 790,470,1 250,480,0 680,470,0 850,530,0"
```

# Conclusion

This critical evaluation on five self-captured clips showed that SAM 2's video tracking is (1) more robust than expected to brief full occlusion and crossings by a look-alike object, while (2) under strong motion blur it confidently tracks a physically meaningless region — the blur smear on a wall; (3) with point prompts on thin structures it can misinterpret which object is meant in the first place; and (4) none of these failures are detectable by presence-based proxy metrics. The failures stem less from data quality per se than from the places where the model's "appearance similarity is everything" assumption diverges from real-world physics — and most of them can be mitigated with lightweight engineering: careful prompt design and anomaly detection over the outputs.

# References {-}

- N. Ravi, V. Gabeur, Y.-T. Hu, R. Hu, C. Ryali, T. Ma, H. Khedr, R. Rädle, C. Rolland, L. Gustafson, E. Mintun, J. Pan, K. V. Alwala, N. Carion, C.-Y. Wu, R. Girshick, P. Dollár, C. Feichtenhofer. "SAM 2: Segment Anything in Images and Videos." arXiv:2408.00714, 2024. https://github.com/facebookresearch/sam2
- A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson, T. Xiao, S. Whitehead, A. C. Berg, W.-Y. Lo, P. Dollár, R. Girshick. "Segment Anything." ICCV 2023.
- C. Ryali, Y.-T. Hu, D. Bolya, C. Wei, H. Fan, P.-Y. Huang, V. Aggarwal, A. Chowdhury, O. Poursaeed, J. Hoffman, J. Malik, Y. Li, C. Feichtenhofer. "Hiera: A Hierarchical Vision Transformer without the Bells-and-Whistles." ICML 2023.
