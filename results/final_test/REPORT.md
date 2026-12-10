# Final test result

Setup: refined keypoints, body features, 2 s windows, GRU, 40 epochs (last epoch), smoothing k = 5; trained on all 15 training videos (337 windows); seeds [42, 1, 2].
Test: 6 videos from channels not used in training; rejected before evaluation: lunge_t02, squat_t02.

| metric | mean ± std (3 seeds) |
|---|---|
| frame accuracy (smoothed) | 0.935 ± 0.008 |
| window accuracy (smoothed) | 0.942 ± 0.009 |
| window accuracy (no smoothing) | 0.927 ± 0.010 |
| video accuracy (mean probability) | 1.000 ± 0.000 |

Confusion matrix, smoothed windows, sum of 3 seeds (rows = true, columns = predicted):

| | jumping_jack | lunge | squat |
|---|---|---|---|
| **jumping_jack** | 276 | 0 | 0 |
| **lunge** | 0 | 318 | 0 |
| **squat** | 40 | 11 | 237 |

Per video (mean of 3 seeds):

| video | windows | frame acc | window acc | predicted share (jj / lunge / squat) | video prediction |
|---|---|---|---|---|---|
| jumping_jack_t01 | 13 | 1.00 | 1.00 | 1.00 / 0.00 / 0.00 | jumping_jack |
| jumping_jack_t02 | 79 | 1.00 | 1.00 | 1.00 / 0.00 / 0.00 | jumping_jack |
| lunge_t01 | 38 | 1.00 | 1.00 | 0.00 / 1.00 / 0.00 | lunge |
| lunge_t03 | 68 | 1.00 | 1.00 | 0.00 / 1.00 / 0.00 | lunge |
| squat_t01 | 28 | 1.00 | 1.00 | 0.00 / 0.00 / 1.00 | squat |
| squat_t03 | 68 | 0.75 | 0.75 | 0.20 / 0.05 / 0.75 | squat |
