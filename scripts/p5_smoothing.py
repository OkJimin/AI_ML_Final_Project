"""
Compare window lengths and temporal smoothing on the held-out cross-validation
probabilities saved by `p3_train_mlp.py --cv` (results/classification/cvprob_*.npz).

    python scripts/p5_smoothing.py --runs refined_body_gru refined_body_2s_gru --seeds 42 1 2

1 s and 2 s windows give different sets of windows, so they are compared per
*frame*: a frame gets the mean probability of every window that covers it, and
only frames covered in every compared run are scored.

Smoothing k = centred moving average over k consecutive windows of the same
video (0.5 s apart), applied to the window probabilities before the frame
step. k = 1 is no smoothing. This is what p4_predict.py --smooth k does.

Reported per run and k (mean over seeds):
    frame acc   share of scored frames whose label is correct
    flips/min   label changes per minute of scored video (ground truth: 0)
"""

from pathlib import Path
import argparse
import json

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results" / "classification"
STRIDE = 15
FPS = 30.0


def smooth_windows(prob, start, k):
    """Centred moving average over k neighbouring windows (by start frame)."""
    if k <= 1:
        return prob
    half = (k // 2) * STRIDE
    out = np.empty_like(prob)
    for i, s in enumerate(start):
        m = np.abs(start - s) <= half
        out[i] = prob[m].mean(0)
    return out


def frame_probs(prob, start, seq_len):
    """{frame: mean probability of all windows covering it}"""
    acc, cnt = {}, {}
    for p, s in zip(prob, start):
        for f in range(s, s + seq_len):
            acc[f] = acc.get(f, 0) + p
            cnt[f] = cnt.get(f, 0) + 1
    return {f: acc[f] / cnt[f] for f in acc}


def load(run, seed):
    tag = run + ("" if seed == 42 else f"_s{seed}")
    d = np.load(RESULT_DIR / f"cvprob_{tag}.npz")
    seq_len = json.loads((ROOT / "data" / "dataset" / run.rsplit("_", 1)[0] / "meta.json").read_text())["seq_length"]
    return d, seq_len


def evaluate(runs, seeds, ks):
    # frames covered in every run (same videos, same seeds-independent windows)
    covered = None
    for run in runs:
        d, L = load(run, seeds[0])
        cov = {(str(v), f) for v in set(d["video"]) for s in d["start"][d["video"] == v] for f in range(s, s + L)}
        covered = cov if covered is None else covered & cov
    n_frames = len(covered)

    table = {}
    for run in runs:
        for k in ks:
            accs, flips = [], []
            for seed in seeds:
                d, L = load(run, seed)
                correct, changes = 0, 0
                for v in sorted(set(d["video"])):
                    m = d["video"] == v
                    order = np.argsort(d["start"][m])
                    prob = d["prob"][m][order]; start = d["start"][m][order]; y = d["y"][m][0]
                    fp = frame_probs(smooth_windows(prob, start, k), start, L)
                    frames = sorted(f for f in fp if (str(v), f) in covered)
                    lab = np.array([fp[f].argmax() for f in frames])
                    correct += (lab == y).sum()
                    # count changes only between consecutive frames
                    fr = np.array(frames)
                    changes += int(((lab[1:] != lab[:-1]) & (np.diff(fr) == 1)).sum())
                accs.append(correct / n_frames)
                flips.append(changes / (n_frames / FPS / 60))
            table[(run, k)] = (np.mean(accs), np.std(accs, ddof=1) if len(accs) > 1 else 0.0, np.mean(flips))
    return table, n_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["refined_body_gru", "refined_body_2s_gru"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    ap.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 7])
    args = ap.parse_args()

    table, n = evaluate(args.runs, args.seeds, args.k)
    print(f"Scored frames (covered in every run): {n}  ({n / FPS / 60:.1f} min)\n")
    print(f"{'run':<24}{'k':>3}  {'frame acc':>16}  {'flips/min':>9}")
    for (run, k), (a, s, fl) in table.items():
        print(f"{run:<24}{k:>3}  {a:>9.3f} ± {s:.3f}  {fl:>9.1f}")


if __name__ == "__main__":
    main()
