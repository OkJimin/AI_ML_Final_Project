# Home-training action classification: squat · lunge · jumping jack

A classifier that tells **squat / lunge / jumping jack** from 3D body keypoints (MediaPipe BlazePose)
of a video. Training: 15 YouTube videos (5 people per class). Test: 6 videos from channels not used
in training. Final model: body-frame features, 2 s windows, 1-layer GRU, smoothing over 5 windows.

## 1. Setup

Python **3.10** (conda), CUDA optional (CPU works).

```bash
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install -r requirements.txt
```

`ffmpeg` on the PATH is needed only for the demo video (step 3).

## 2. Training (rerun order p1_2 → p2 → p3 → p6)

The repository contains the extracted keypoints (`data/raw_keypoints`, `data/test_keypoints`) and the
labels / active segments (`data/segments.json`), so no video download is needed.

```bash
python scripts/p1_2_post_processing.py            # keypoints -> data/processed (raw / target / refined)
python scripts/p1_2_post_processing.py --test     # test keypoints -> data/test_processed
python scripts/p2_create_dataset.py --source refined --features body --seconds 2   # -> data/dataset/refined_body_2s
python scripts/p3_train_mlp.py --data refined_body_2s --model gru --cv --seed 42   # 5-fold CV by video (also --seed 1, 2)
python scripts/p3_train_mlp.py --data refined_body_2s --model mlp --cv --seed 42   # baseline MLP, same setting
python scripts/p5_smoothing.py --runs refined_body_2s_mlp refined_body_2s_gru --k 1 5   # frame accuracy with smoothing
python scripts/p6_final_test.py                   # train on all 15 videos (3 seeds), evaluate the test videos once
python scripts/p6_final_test.py --model mlp       # baseline MLP on the same test videos (comparison only)
python scripts/p8_figures.py                      # confusion matrices -> results/confusion_matrix*.png
python scripts/p10_self_test.py                   # self-filmed video: keypoints -> 4 clips -> data/self_processed
python scripts/p6_final_test.py --self            # same frozen setup on the self-filmed clips (also --model mlp)
```

`p6_final_test.py` saves the final model as `checkpoints/final_refined_body_2s_gru.pth` (included).

**Reproducibility.** The numbers in this README and the report were produced on GPU
(Python 3.14, torch 2.11 + CUDA 12.8); rerunning there gives the same values. All steps above were also
rerun from a fresh clone in the Python 3.10 CPU environment from section 1 (about 70 min in total).
The dataset comes out identical, and the GRU numbers stay within their ± ranges
(CV frame acc 0.978 and test frame acc 0.935 unchanged, video acc 6/6). CPU and GPU arithmetic
differ slightly, so single values can move: the baseline MLP is the most sensitive
(CV frame acc 0.916 → 0.940 on CPU, test 0.946 → 0.945).

## 3. Demo

```bash
# per-window prediction timeline for one clip (final model, smoothing 5)
python scripts/p4_predict.py data/test_processed/lunge/lunge_t01_refined.npy

# demo video with labels on every frame: needs the test videos, downloaded locally first
python scripts/p1_create_raw_keypoints.py --test --only squat_t01 squat_t03 jumping_jack_t01 jumping_jack_t02 lunge_t01 lunge_t03
python scripts/p7_demo_video.py                   # -> results/demo/demo.mp4
python scripts/p9_report_figures.py               # report figures -> results/report_figures (needs the videos)
```

Videos (source and demo) are not in the repository.

## 4. Results

| | baseline MLP | **final GRU** |
|---|---|---|
| 5-fold CV, frame accuracy (smoothed) | 0.916 ± 0.017 | **0.978 ± 0.022** |
| Test (6 unseen videos), frame accuracy (smoothed) | 0.946 ± 0.006 | 0.935 ± 0.008 |
| Test, video accuracy | 6 / 6 | 6 / 6 |
| Self-filmed video (4 clips), frame accuracy (smoothed) | 0.987 ± 0.013 | **1.000 ± 0.000** |
| Self-filmed, clip accuracy | 4 / 4 | 4 / 4 |

Mean ± std over 3 seeds. All test errors are in one edited tutorial (squat_t03: standing pauses,
zoom cuts, a barbell squat with the hands up → jumping jack). On the test set the baseline is
slightly better, entirely on squat_t03; the GRU was chosen by cross-validation before testing.
Confusion matrices: `results/confusion_matrix.png`, `results/confusion_matrix_baseline.png`.
Every experiment (diagnosis → change → result): `results/classification/SUMMARY.md`.

**Self-filmed video.** One 47 s phone video of the author (new person, room, camera and clothes:
a winter jacket) in one take: jumping jacks, squats seen from the side, lunges (side view) and
squats facing the camera, cut into four clips by `scripts/p10_self_test.py`. The GRU is correct on
every window of all four clips; the MLP misses part of the front-view squat (→ jumping jack).
19–26 s was first mislabelled as lunges and corrected to side-view squats from the author's account
(details: `results/classification/SUMMARY.md`, section 9).
Results: `results/final_test_self/`, `results/final_test_mlp_self/`. The video is not in the
repository; its keypoints are (`data/self_keypoints/self_01.npz`). The face is pixelated in the
report figure and the demo (`hide_face` in `p10_self_test.py`).

## Classification details

- `--source raw | target | refined`: which post-processing stage to train on (no measurable difference)
- `--features xyz` (33 × 3 joints), `eng` (pelvis-centred, scale-normalised joints + 8 joint angles + leg layout)
  or `body` (joints in the body's own frame + feet side-by-side / front-back distance + left/right asymmetry)
- `--seconds 2`: 2 s windows every 0.5 s; input tensor (N, 60, 115) for body features
- `--model mlp | cnn | gru`, `--augment` (random rotation around the vertical axis)
- every clip is resampled to 30 fps; a window is dropped when > 20 % of its frames are unusable:
  person not detected, body cut off by the image border (close-up shots), or outside the active
  segments in `data/segments.json` (non-exercise stretches ≥ 2 s removed; rule and reason per clip in the file)

## 3D motion post-processing (Assignment 02)

Raw → height-corrected → refined, quality on clips 01–03:

| (range over 3 clips) | Jitter (m/s²) ↓ | Bone length CV (%) ↓ | Jumps (jumping jack) |
|---|---|---|---|
| Raw | 7.0 – 15.3 | 6.5 – 8.6 | – |
| Height-corrected | 8.6 – 16.6 | 6.5 – 8.6 | 0 |
| **Refined** | **3.7 – 7.1** | **0.0** (constraint) | **22** |

Per-clip and per-class numbers: `results/metrics.csv`, `results/metrics_by_class.csv`.

### Pipeline

```
scripts/p1_create_raw_keypoints.py   download clips + extract 3D world & 2D image landmarks  -> data/raw_keypoints/<class>/*.npz
scripts/p1_2_post_processing.py      height correction + 7-step refinement                     -> data/processed/<class>/
scripts/p1_3_analyze_motion.py       quality metrics + plots                                    -> results/metrics.csv, *_analysis.png
scripts/p1_4_render_comparison.py    4-panel comparison video (video | raw | corrected | refined) -> results/*_compare.mp4
```

#### Refinement steps (`utils/motion.py`)

1. **Spike & bad-frame removal**: a joint far from its neighbors' midpoint (> 8·MAD, ≥ 5 cm) is dropped; frames with > 30 % bad joints or next to a lost frame are dropped as a whole
2. **Gap interpolation**: linear, per joint and axis
3. **Left/right swap check**: swap a limb when that halves the frame-to-frame motion
4. **Low-pass filter**: 4th-order Butterworth, 6 Hz, zero-phase (`filtfilt`)
5. **Bone-length constraint**: every bone is set to its clip median; directions are kept
6. **Jump & shift recovery**: horizontal shift and flight height from the 2D video (pixel → m by body-length ratio); a jump needs *both* feet above their own local floor line
7. **Foot-contact grounding**: lowest heel/toe on y = 0, plus flight height during jumps; the whole body moves, nothing is clamped

### Outputs

| File | Shape | Description |
|---|---|---|
| `*_raw.npy` | (T, 33, 3) | extracted joints (detected frames only) |
| `*_target.npy` / `.csv` | (T, 33, 3) | height correction: lowest toe snapped to y = 0 per frame |
| `*_refined.npy` / `.csv` | (T, 33, 3) | full refinement, every video frame |

The `.csv` files (`frame, landmark, x, y, z, visibility`) can be loaded directly in Unity.

### Training videos (YouTube)

| Clip | Channel | Link |
|---|---|---|
| squat_01 | StrongHER Fitness | https://youtube.com/shorts/AKeLM6hikvc |
| squat_02 | Platinum Physical Therapy | https://youtube.com/shorts/uBuYwpxkDt8 |
| squat_03 | DTS Fitness Education | https://youtube.com/shorts/Xe0R8Subqjc |
| squat_04 | XHIT Daily | https://www.youtube.com/watch?v=xqvCmoLULNY |
| squat_05 | Bupa Health | https://www.youtube.com/watch?v=m0GcZ24pK6k |
| jumping_jack_01 | Ageless Beast | https://youtube.com/shorts/dXcktD31PeQ |
| jumping_jack_02 | Courtneyofitness | https://youtube.com/shorts/7Pxr4xOrhNk |
| jumping_jack_03 | PULSEFIT | https://youtube.com/shorts/w2NlCDtfbzE |
| jumping_jack_04 | Get Healthy U | https://www.youtube.com/watch?v=Q4QnlZs9PqI |
| jumping_jack_05 | FitnessBlender | https://www.youtube.com/watch?v=c4DAnQ6DtF8 |
| lunge_01 | Girls Gone Strong | https://youtube.com/shorts/WZ7Vm7zeQh8 |
| lunge_02 | Ally Sieff | https://youtube.com/shorts/piq_47CLDtg |
| lunge_03 | Face-Off Fitness | https://youtube.com/shorts/b_2qgdXT_QQ |
| lunge_04 | Functional Effect Fitness & Rehabilitation | https://www.youtube.com/watch?v=vGwJJzvSJ5k |
| lunge_05 | Get Healthy U | https://www.youtube.com/watch?v=d9WKW5Ahy5I |

### Test videos (not used for training or validation)

| Clip | Channel | Link |
|---|---|---|
| squat_t01 | FightCamp | https://www.youtube.com/shorts/J0svvW5LDVY |
| squat_t03 | KevTheTrainer | https://www.youtube.com/shorts/Qgpxx1Bxmgs |
| jumping_jack_t01 | Death Fitness | https://www.youtube.com/watch?v=BNbF52zYRIM |
| jumping_jack_t02 | Horton Barbell | https://www.youtube.com/watch?v=Nm3cNG94bEs |
| lunge_t01 | StrengthLog | https://www.youtube.com/watch?v=lZ7sW0sW9K8 |
| lunge_t03 | Live Lean TV | https://www.youtube.com/watch?v=B7VQJiVv3xw |
| jumping_jack_s01 / squat_s01 / lunge_s01 / squat_s02 | self-filmed (author), one video | – |

squat_t02 and lunge_t02 were downloaded but rejected before evaluation (see `data/segments.json`).

All clips are used for coursework analysis only.

---
옥지민 · 20240742
