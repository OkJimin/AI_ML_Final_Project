# Final test result

Setup: refined keypoints, body features, 2 s windows, MLP, 40 epochs (last epoch), smoothing k = 5; trained on all 15 training videos (337 windows); seeds [42, 1, 2].
Test: 4 clips cut from one self-filmed video (scripts/p10_self_test.py); the person, room and camera are not in the training data.

| metric | mean ± std (3 seeds) |
|---|---|
| frame accuracy (smoothed) | 0.987 ± 0.013 |
| window accuracy (smoothed) | 0.969 ± 0.027 |
| window accuracy (no smoothing) | 0.948 ± 0.018 |
| video accuracy (mean probability) | 1.000 ± 0.000 |

Confusion matrix, smoothed windows, sum of 3 seeds (rows = true, columns = predicted):

| | jumping_jack | lunge | squat |
|---|---|---|---|
| **jumping_jack** | 78 | 0 | 0 |
| **lunge** | 0 | 51 | 0 |
| **squat** | 6 | 0 | 57 |

Per video (mean of 3 seeds):

| video | windows | frame acc | window acc | predicted share (jj / lunge / squat) | video prediction |
|---|---|---|---|---|---|
| jumping_jack_s01 | 26 | 1.00 | 1.00 | 1.00 / 0.00 / 0.00 | jumping_jack |
| lunge_s01 | 17 | 1.00 | 1.00 | 0.00 / 1.00 / 0.00 | lunge |
| squat_s01 | 10 | 1.00 | 1.00 | 0.00 / 0.00 / 1.00 | squat |
| squat_s02 | 11 | 0.93 | 0.82 | 0.18 / 0.00 / 0.82 | squat |
