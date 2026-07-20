# Where captured videos go (data/raw/)

Place your recorded mp4 files here **using exactly the file names below**. The pipeline (`extract_frames.py`) looks up videos by these names.

## Rules
- **One clip = one condition** (never mix conditions), so that failure causes stay separable.
- 10-30 seconds each, ~30 fps. Landscape phone orientation recommended.
- 1-3 objects at most. The target must be clearly visible in the first frame (the prompt is placed there).
- After shooting, fill in `lighting / distance_speed / notes` in `data/metadata.csv`.

## The 5 clips to shoot (scoped down for time)
| file name | condition varied | targeted failure | shooting tips |
|---|---|---|---|
| `A_baseline.mp4` | bright, slow, no occlusion, simple background | secure a success case | keep the target large and centered, move it slowly |
| `B1_occlusion_short.mp4` | brief occlusion (1-2 s) -> reappears at the same spot | re-identification failure | **fully** hide it with a hand or another object, then reveal |
| `D_similar.mp4` | a look-alike passes/crosses near the target | ID switch | make the look-alike **cross right next to** the target / swap positions |
| `E_fastmotion.mp4` | fast movement (motion blur) | tracking lag / loss | swing quickly edge-to-edge several times |
| `F_thin.mp4` | thin object (cable / cord / stem) | mask boundary collapse | pick something genuinely thin; the point of interest is **boundary roughness** rather than losing the target |

> Using the **same object across A/B1/D/E** is efficient (D additionally needs one "look-alike"). Only `F` switches to a thin object.
> C/G/H/I were dropped for time; they are documented as out of scope in report/.
