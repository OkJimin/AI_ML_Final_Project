# Action classification results (2026-12-07)

Data: 15 videos (5 per class), 30 fps resampled, 1 s windows (30 frames) every 0.5 s, 571 windows.
Windows where the person was detected in < 80 % of frames are dropped (refined clips fill undetected
stretches with a held pose: jumping_jack_05, lunge_05, squat_04, squat_05).

Evaluation: 5-fold cross-validation **by video**. Fold k holds out one whole video per class (3 videos).
Accuracy is taken at the last epoch (no early stopping on the held-out fold).
"Video acc" = majority vote of a video's windows (15 videos, so one video = 6.7 %).

## 1. Seed 42, all combinations (window acc / video acc)

| data | MLP | MLP+aug | CNN | CNN+aug | GRU | GRU+aug |
|---|---|---|---|---|---|---|
| raw_xyz     | .662/.67 | .736/.73 | .715/.87 | .849/.93 | .702/.73 | .783/.93 |
| target_xyz  | .797/.93 | .863/.93 | .720/.87 | .788/.93 | .828/1.0 | .802/.93 |
| refined_xyz | .683/.73 | .776/.87 | .722/.87 | .804/.87 | .650/.80 | .820/1.0 |
| raw_eng     | .662/.80 | .814/1.0 | .786/.93 | .813/.93 | .709/.73 | .755/.87 |
| target_eng  | .702/.73 | .802/.93 | .776/.93 | .790/.93 | .701/.73 | .800/.87 |
| refined_eng | .678/.73 | .797/.93 | .743/.87 | .811/.93 | .669/.67 | .839/1.0 |

Raw log: `grid_seed42.txt`, per-run detail: `cv_*.json`.

## 2. With augmentation, 3 seeds (42, 1, 2): window accuracy mean ± std

| data | CNN+aug | GRU+aug |
|---|---|---|
| raw_xyz     | 0.811 ± 0.060 | 0.783 ± 0.002 |
| refined_xyz | 0.835 ± 0.034 | 0.807 ± 0.012 |
| raw_eng     | 0.813 ± 0.022 | 0.791 ± 0.039 |
| target_eng  | 0.792 ± 0.042 | 0.838 ± 0.033 |
| refined_eng | 0.813 ± 0.035 | 0.804 ± 0.030 |

Raw log: `augment_3seeds.txt`. GPU training is not bit-exact, so a rerun of the same seed can differ by a few points.

## 3. Squat ↔ lunge: body-frame features (`--features body`)

Diagnosis: measured against the camera, "feet apart" looks the same for a squat seen from the side
and a lunge seen from the side. Measured against the body's own hip line, it does not:
front-back foot distance (max within a 1 s window, median) is 0.07 for squats vs 0.49 for lunges.
lunge_04/05 are step-in lunges (feet together most of the time), so 1 s windows can catch only
the standing phase.

`body` = joints turned into the body frame (x = hip line, smoothed over 1 s; z = facing direction),
plus 8 joint angles + feet side-by-side / front-back / height difference, knees front-back,
knee & hip angle asymmetry, wrist height, pelvis height (115 dims). Because the frame follows the
body, the camera direction is already removed; yaw augmentation is not needed (and hurts).

3 seeds each, 5-fold video CV, CNN:

| setup | window acc | video acc | squat recall | lunge recall | squat↔lunge errors (3 seeds) |
|---|---|---|---|---|---|
| refined_eng + aug (before) | 0.813 ± 0.035 | 0.91 | 0.73 | 0.86 | 129 |
| **refined_body** | **0.863 ± 0.002** | **1.00** | 0.81 | **0.94** | **44** |
| refined_body + aug | 0.820 ± 0.030 | 0.96 | 0.76 | 0.92 | 113 |
| refined_body, 2 s windows | 0.869 ± 0.030 | 0.98 | 0.82 | 0.93 | 56 |
| refined_eng + aug, 2 s windows | 0.882 ± 0.014 | 0.96 | 0.82 | 0.92 | 106 |

Per video (window acc, 3-seed mean), before → after: lunge_01 0.67 → 0.92, lunge_04 0.77 → 0.99,
squat_05 0.45 → 0.84, squat_04 0.71 → 0.62.

- Squat↔lunge errors drop by about two thirds; the CNN result is also the most stable (± 0.002).
- 2 s windows raise eng+aug overall but leave squat↔lunge errors high; with body features they add nothing clear.
- **Remaining error**: squats now go mostly to *jumping jack* (89 of 123 squat errors), mainly squat_04,
  and jumping jacks to lunge (71). squat_04 is the next thing to inspect.
- Raw vs refined with body features (2 s, GRU): raw 0.875, target 0.877, refined 0.839; with CNN
  refined is best (0.869 vs 0.842 / 0.821). Post-processing still shows no consistent effect.

Raw log: `squat_lunge_3seeds.txt`. (Sections 1–3 are before the squat_04 filter of section 4.)

## 4. squat_04: filtering unusable frames

squat_04 is an edited tutorial video: 0–19.5 s the instructor stands and explains, there are
close-up shots that cut off the head or the feet (20.8–23.2 s, 30.9–32.8 s, 35.0–35.6 s), and it
ends standing. Those windows were labelled "squat" but contain no squat, and most of the
squat → jumping jack errors came from them.

Two rules were added to `p2_create_dataset.py` (a frame counts like an undetected frame):
- **body cut off**: nose, shoulders, hips, knees or ankles outside the image (2D landmarks).
  Applied to every clip; it only fires on squat_04 (12 % of its frames, 0 % elsewhere).
- **active segments** (`data/segments.json`): squat_04 kept from 19.5 s (first descent) to 42.0 s
  (end of the last rep). This is a manual, documented trim.

squat_04 goes from 85 to 28 windows; all other clips are unchanged (514 windows in total).

3 seeds, 5-fold video CV, body features, no augmentation:

| data | CNN | GRU |
|---|---|---|
| raw_body     | 0.909 ± 0.021 | 0.910 ± 0.022 |
| target_body  | **0.944 ± 0.008** | 0.919 ± 0.012 |
| refined_body | 0.900 ± 0.010 | 0.925 ± 0.015 |

refined_body, before → after (3-seed totals):

| | CNN before | CNN after | GRU before | GRU after |
|---|---|---|---|---|
| accuracy on the 14 unchanged videos | 0.905 | 0.895 | 0.878 | 0.921 |
| squat_04 (kept windows) | 0.62 | 0.99 | 0.65 | 0.99 |
| squat → jumping jack errors | 89 | 6 | 72 | 0 |
| squat ↔ lunge errors | 44 | 32 | 93 | 24 |
| squat recall | 0.81 | 0.95 | 0.78 | 0.97 |

- Part of the higher overall accuracy comes from **removing bad windows from the evaluation**, not
  only from better training: on the 14 unchanged videos CNN does not change (within noise), GRU
  improves by about 4 points (the mislabelled windows were hurting its training).
- Remaining main error: jumping jack → lunge (51 CNN / 38 GRU).
- raw / target / refined still do not rank consistently (target is best with CNN, refined with GRU);
  post-processing has no clear effect on classification.
- Default checkpoint then: refined_body GRU (retrained in section 5).

Raw log: `filtered_3seeds.txt`; pre-filter JSONs kept in `before_filter/`.

## 5. Same trimming rule for all 15 clips (2026-12-08)

Section 4 trimmed only squat_04, the clip that had already shown errors, which risks picking
the data to fit the results. So every clip was reviewed with one rule, decided before looking at
any prediction (frame contact sheets + knee / pelvis / wrist curves):

- **keep** the labelled exercise, including variants (low-impact jacks, side-view jacks, held lunges, slow reps) and breaks < 2 s
- **remove** any non-exercise stretch of **≥ 2 s**: talking/standing intros and outros, standing
  pauses between reps/sets, demonstrations of something else (arm-only tips)

Result (`data/segments.json`, with the reason per clip): 7 clips trimmed (jj_02, jj_04, lunge_04,
lunge_05, squat_01, squat_04, squat_05), 8 used whole. jumping_jack_05's side-view part is the
exercise and stays. Windows: 514 → 375 (27 % were not exercise). lunge_04 has only 2 lunges (9 windows).

3 seeds, 5-fold video CV, body features:

| data | CNN | GRU |
|---|---|---|
| raw_body     | 0.892 ± 0.042 | **0.929 ± 0.007** |
| target_body  | 0.904 ± 0.048 | 0.920 ± 0.011 |
| refined_body | 0.917 ± 0.054 | 0.922 ± 0.006 |

Video accuracy (majority vote): GRU 1.00 for all three sources.

refined_body GRU, errors over 3 seeds, before (section 4 data) → after:

| | JJ→lunge | lunge→JJ | lunge→squat | squat→lunge | squat→JJ |
|---|---|---|---|---|---|
| before | 38 | 53 | 8 | 16 | 0 |
| after  | 31 | 29 | 13 | 9 | 3 |

- **Overall accuracy does not change** (GRU 0.925 → 0.922). The trimming removes label noise
  and makes the evaluation honest; it is not a score improvement. CNN gets less stable (± 0.05)
  with 27 % less data; GRU stays stable, so GRU is the default (`checkpoints/best_refined_body_gru.pth`).
- jumping_jack_04 improves (0.86 → 0.97): its errors were the talking intro.
- **Remaining errors are real failures, not label noise:**
  - jumping_jack_05 side view (0.77): almost all JJ→lunge errors. No side-view jumping jacks in
    training; in profile MediaPipe underestimates the sideways leg spread (0.34 → 0.22).
  - lunge_01 / lunge_03 (0.75 each): lunge → jumping jack / squat. Not yet inspected.
- raw / target / refined: 0.929 / 0.920 / 0.922 with GRU. **Post-processing still has no measurable
  effect on classification.**

Raw log: `segments_3seeds.txt`; section-4 JSONs kept in `before_segments/`.

## 6. Window length and temporal smoothing (2026-12-09)

lunge_01 / lunge_03 are reverse lunges. Their wrong windows are the standing moment between reps
(feet together, knees straight): a 1 s window that is mostly standing looks like none of the three
exercises, and the model then decides by arm pose (hands on hips → jumping jack, hands at the chest
→ squat, as in most squat videos). This is ambiguity of short windows, not label noise.

Tested: 2 s windows (every window contains a step) and smoothing (each window's probabilities averaged
with its k neighbours, 0.5 s apart). 1 s and 2 s produce different windows, so they are compared
**per frame** (a frame takes the mean probability of the windows covering it) on the 5,970 frames
(3.3 min) covered by both. `scripts/p5_smoothing.py`, 3 seeds, held-out CV probabilities:

| setup | frame acc (GRU) | label flips / min (GRU) | frame acc (CNN) | flips / min (CNN) |
|---|---|---|---|---|
| 1 s, no smoothing | 0.930 ± 0.011 | 5.8 | 0.920 ± 0.057 | 6.2 |
| 1 s, k = 5        | 0.966 ± 0.013 | 1.2 | 0.951 ± 0.048 | 1.2 |
| 2 s, no smoothing | 0.971 ± 0.018 | 2.0 | 0.972 ± 0.022 | 0.7 |
| **2 s, k = 5**    | **0.979 ± 0.021** | **0.9** | 0.977 ± 0.020 | 0.2 |
| 2 s, k = 7        | 0.984 ± 0.020 | 0.5 | 0.978 ± 0.019 | 0.2 |

Window accuracy (own windows): 2 s GRU 0.948 ± 0.014, 2 s CNN 0.963 ± 0.025 (1 s: 0.922 / 0.918).
Raw log: `window_length_3seeds.txt`.

Per video, GRU frame accuracy, 1 s k=1 → 2 s k=5: lunge_01 0.81 → 1.00, lunge_03 0.65 → 0.89,
squat_02 0.82 → 1.00, jumping_jack_05 0.85 → 0.90; all others ≥ 0.94.

- Both help; a longer window does most of the work, smoothing adds a little and removes most label flicker.
  Gains flatten after k = 5–7.
- **Cost**: a label now uses ~3 s of motion (2 s window ± 0.5 s), so it reacts about 1–1.5 s later to a
  change of exercise. Fine for offline demo videos; for a live app it is a latency trade-off.
- jumping_jack_05's side view stays the main error (0.90): it is missing training data, which context cannot fix.
- **New default**: 2 s windows + k = 5 (`checkpoints/best_refined_body_2s_gru.pth`, `p4_predict.py --smooth 5`).

## 7. Final test on independent videos (2026-12-09, run once)

Setup frozen from sections 3–6 before testing: refined keypoints, body features, 2 s windows,
GRU, 40 epochs (last epoch, no selection), smoothing k = 5, trained on **all 15 training videos**,
3 seeds. `scripts/p6_final_test.py` → `results/final_test/`.

Test set: 8 videos downloaded from channels not used in training; reviewed with the same trimming rule
before any prediction; 2 rejected for breaking the selection conditions (squat_t02: two people /
split screen; lunge_t02: ~3 reps, person leaves frame). 6 videos, 2 per class, 294 windows. New
viewpoints compared to training: front-view squat (squat_t01, 0–10 s) and near-front lunge (lunge_t01).

| metric | mean ± std (3 seeds) |
|---|---|
| frame accuracy (smoothed) | **0.935 ± 0.008** |
| window accuracy (smoothed) | 0.942 ± 0.009 |
| window accuracy (no smoothing) | 0.927 ± 0.010 |
| video accuracy | **1.00** (6 / 6, every seed) |

Confusion (smoothed windows, 3 seeds): jumping jack 276 / 276 and lunge 318 / 318 correct;
squat 237 / 288 (40 → jumping jack, 11 → lunge).

- 5 of 6 videos are 1.00, including the **front-view squat and near-front lunge** that the training
  set does not have: the body-frame features carry over to new viewpoints here.
- **All errors are in squat_t03** (0.75), an edited tutorial: standing pauses with arms at the sides
  (11–12.5 s), the last rep with hands clasped at the chest and standing up from it (72–74 s), zoom-blur transitions and a barbell squat with the hands up at the bar
  (16.5–19 s) → jumping jack; a leg close-up stretch (46.5–47.5 s) → lunge. The same two weaknesses
  as in CV: standing poses are ambiguous, and arm position is used as a cue.
- Test accuracy (0.935) is a little below the CV estimate (0.979), as expected for new people and
  editing styles; the CV estimate was optimistic but in the right range.
- Side-view jumping jacks (the main CV error) are not in the test set, so that limitation remains untested.

Final model for the demo: `checkpoints/final_refined_body_2s_gru.pth` (seed 42; `p4_predict.py` default).

Demo video: `results/demo/demo.mp4` (2:16, `scripts/p7_demo_video.py`). It shows the 6 test clips with the
skeleton, true label, prediction and class probabilities on every frame, and a prediction timeline;
then the squat_t03 failures, and at the end the self-filmed clips (section 9, face pixelated). No model explanation in the video (course rule). Predictions are offline (a 2 s window looks ~1 s ahead).

## 8. Baseline MLP on the final setting (2026-12-10)

The course asks for a comparison with the provided baseline MLP (`ActionMLP` in `p3_train_mlp.py`:
flatten → 128 → 64 → 3). Same data (refined_body_2s), same training (40 epochs, last epoch), 3 seeds.

| model | CV window acc | CV frame acc (k = 5) | CV flips / min | test frame acc (k = 5) |
|---|---|---|---|---|
| baseline MLP | 0.901 ± 0.020 | 0.916 ± 0.017 | 1.5 | **0.946 ± 0.006** |
| CNN | 0.962 ± 0.025 | 0.976 ± 0.021 | 0.2 | — |
| **GRU (final)** | 0.949 ± 0.015 | **0.978 ± 0.022** | 0.9 | 0.935 ± 0.008 |

- In CV the MLP is clearly worse: its errors are jumping jack → lunge (55 windows vs 19 for GRU),
  mostly jumping_jack_05's side view, and lunge → squat (28 vs 6).
- **On the test set the MLP is slightly better (0.946 vs 0.935).** The whole difference is squat_t03
  (0.79 vs 0.75, a few windows); the other 5 test videos are 1.00 for both. The test set has no side-view
  jumping jacks, where the MLP fails in CV, so it cannot separate the two models. The final model stays
  GRU because it was chosen by CV before testing; switching after seeing the test would be test-set selection.
- CNN and GRU are equal within noise on 2 s windows; GRU was kept because it was the more stable one
  on 1 s windows (section 5, CNN ± 0.05).

Figures: `results/confusion_matrix.png`, `results/confusion_matrix_baseline.png` (`scripts/p8_figures.py`).
Logs: `baseline_mlp_3seeds.txt`, `results/final_test_mlp/`.

## 9. Self-filmed video (2026-12-12)

One 47 s phone video of the author (1080×1920, 24 fps; indoor hall, winter jacket) in one take:
jumping jacks, squats seen from the side, lunges (side view), squats facing the camera.
Person, room, camera and clothes are all new to the model. `scripts/p10_self_test.py` cuts it into
four clips with segments from the frames and motion curves (walking in and out removed).
Evaluation: the unchanged frozen setup (`p6_final_test.py --self`, same training run, 3 seeds);
nothing was tuned on this video.

| clip | time | view | windows | GRU frame acc | MLP frame acc |
|---|---|---|---|---|---|
| jumping_jack_s01 | 3.8–18.6 s | front | 26 | **1.00** | 1.00 |
| squat_s01 | 19.0–26.0 s | side | 10 | **1.00** | 1.00 |
| lunge_s01 | 26.0–36.3 s | side | 17 | **1.00** | 1.00 |
| squat_s02 | 36.5–44.0 s | front | 11 | **1.00** | 0.93 |
| all (frame acc, k = 5) | | | 64 | **1.000 ± 0.000** | 0.987 ± 0.013 |

Clip-level prediction (mean probability): 4 / 4 for both models.

- **Label correction.** In the first pass 19–26 s was labelled as lunges facing the camera, from the
  contact sheet (the feet look staggered). The author, who performed it, says these are squats filmed
  from the side; the knee curves agree (both knees bend together to ≈ 105°, unlike the alternating
  lunges after 27 s). The first evaluation with the wrong label gave lunge 0.56 (those windows were
  predicted squat, i.e. correctly). The labels now follow what was performed; segment times are unchanged
  except the squat / lunge cut at 26.0 s, in the standing pause 25.2–27 s.
- The GRU is correct on every window, including a side-view squat (a squat seen as in the training
  data) and a front-view shallow squat in a bulky jacket (a view the training data barely has).
- The MLP misses part of the front-view squat (squat_s02: 18 % of windows → jumping jack), the same
  arm-position confusion as squat_t03 in section 7.
- Only one person and 64 windows: this checks that the model works on new footage, not a second
  accuracy estimate.

Results: `results/final_test_self/`, `results/final_test_mlp_self/`.

## What sections 1–2 said

- **Yaw-rotation augmentation is the largest effect** (window accuracy rises in 17 of 18 seed-42 pairs, by up to +17 points; the exception is target_xyz GRU).
  Squat/lunge are filmed from the side and jumping jacks from the front, so without it the
  model can partly classify by camera direction instead of movement.
- **Post-processing (raw → refined) gives at most ~+2 points, inside the seed-to-seed spread.**
  With 15 videos this is not a significant difference; report it as "no clear gain", not as an improvement.
- **Model choice matters less than augmentation**; CNN and GRU beat the template MLP.
- **The hardest pair is squat ↔ lunge** (refined_eng CNN+aug: squat recall 0.68, 40 squat windows → lunge).
  Weak videos: squat_05, lunge_01.

## Open issues

- Only 1 video per class per fold, so the numbers are noisy (independent test: section 7; self-filmed: section 9).
- The default checkpoint is selected by best epoch on fold 0, so its "best validation accuracy" is optimistic;
  use the CV numbers above.
