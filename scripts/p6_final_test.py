"""
Final evaluation on the independent test videos (run once).

    python scripts/p6_final_test.py
    python scripts/p6_final_test.py --self    # self-filmed clips (scripts/p10_self_test.py) instead

Frozen setup, chosen by cross-validation on the 15 training videos only
(results/classification/SUMMARY.md, sections 3-6):
    refined keypoints, body-frame features, 2 s windows every 0.5 s,
    1-layer GRU, 40 epochs, no epoch selection, smoothing k = 5.

The model is trained on all 15 training videos (data/dataset/refined_body_2s)
with 3 seeds; the test videos are never seen during training or model choice.
Test clips: data/test_processed/<class>/*_refined.npy, minus the clips listed in
data/segments.json["_test_rejected"]; their trimmed segments come from the same
file and were fixed before this script was run.

Outputs (results/final_test/):
    results.json         all numbers, per seed and per video
    REPORT.md            tables
    <video>_timeline.csv smoothed per-window probabilities (seed 42), for the demo
and checkpoints/final_refined_body_2s_gru.pth (seed 42) for p4 / the demo.
"""

from pathlib import Path
import csv
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import p3_train_mlp as p3                                    # noqa: E402
from p2_create_dataset import prepare, STRIDE, TARGET_FPS    # noqa: E402
from p5_smoothing import smooth_windows, frame_probs         # noqa: E402

DATA = ROOT / "data" / "dataset" / "refined_body_2s"
TEST_DIR = ROOT / "data" / "test_processed"
OUT = ROOT / "results" / "final_test"
CKPT = ROOT / "checkpoints" / "final_refined_body_2s_gru.pth"
MODEL, FEATURES, SMOOTH, SEEDS = "gru", "body", 5, [42, 1, 2]
# --model mlp evaluates the template baseline MLP on the same test set, for comparison only
# (the final model was chosen by cross-validation before testing).


def test_clips():
    seg = json.loads((ROOT / "data" / "segments.json").read_text(encoding="utf-8"))
    rejected = set(seg.get("_test_rejected", {}))
    clips = []
    for path in sorted(TEST_DIR.glob("*/*_refined.npy")):
        name = path.stem[: -len("_refined")]
        if name not in rejected:
            clips.append((path.parent.name, name, path))
    return clips, sorted(rejected)


def confusion(y, p, n):
    cm = np.zeros((n, n), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return cm


def main():
    global MODEL, OUT, CKPT, TEST_DIR
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL, choices=["gru", "cnn", "mlp"])
    ap.add_argument("--self", dest="self_clips", action="store_true",
                    help="evaluate the self-filmed clips in data/self_processed (results/final_test_self*)")
    args = ap.parse_args()
    if args.model != MODEL:
        MODEL = args.model
        OUT = OUT.parent / f"final_test_{MODEL}"
        CKPT = CKPT.parent / f"final_refined_body_2s_{MODEL}.pth"
    if args.self_clips:
        TEST_DIR = ROOT / "data" / "self_processed"
        OUT = OUT.parent / f"{OUT.name}_self"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(DATA / "all.npz")
    X, y = d["X"], d["y"]
    labels = json.loads((DATA / "labels.json").read_text())
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    meta = json.loads((DATA / "meta.json").read_text())
    seq_len = meta["seq_length"]
    clips, rejected = test_clips()
    print(f"Train: {X.shape} from {len(set(d['video']))} videos | test clips: {[c[1] for c in clips]} | rejected: {rejected}")

    # test windows (fixed, independent of the seed)
    test = []
    for cls, name, path in clips:
        info = json.loads((path.parent / f"{name}_info.json").read_text())
        Xt, motion, starts = prepare(path, info["fps"], FEATURES, return_starts=True, seq_len=seq_len)
        test.append({"cls": cls, "name": name, "y": labels[cls], "X": Xt, "start": np.asarray(starts)})

    per_seed = []
    for seed in SEEDS:
        p3.SEED = seed
        # no validation data is used for choices: the last epoch is kept
        model, _, _, mean, std = p3.train_one(X, y, X[:1], y[:1], MODEL, len(names), False, device, verbose=False)
        model.eval()
        mean_t = torch.tensor(mean, dtype=torch.float32, device=device)
        std_t = torch.tensor(std, dtype=torch.float32, device=device)
        if seed == SEEDS[0] and not args.self_clips:     # --self reuses the same training run
            CKPT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "model": MODEL,
                        "labels": labels, "mean": mean, "std": std, "meta": meta,
                        "seq_len": int(X.shape[1]), "n_features": int(X.shape[2])}, CKPT)

        rows, yw, pw_raw, pw_s, fr_y, fr_p = [], [], [], [], [], []
        for c in test:
            with torch.no_grad():
                prob = torch.softmax(model((torch.from_numpy(c["X"]).to(device) - mean_t) / std_t), 1).cpu().numpy()
            ps = smooth_windows(prob, c["start"], SMOOTH)
            fp = frame_probs(ps, c["start"], seq_len)
            flab = np.array([fp[f].argmax() for f in sorted(fp)])
            raw_pred, sm_pred = prob.argmax(1), ps.argmax(1)
            rows.append({"video": c["name"], "label": c["cls"], "windows": len(prob),
                         "window_acc_raw": float((raw_pred == c["y"]).mean()),
                         "window_acc": float((sm_pred == c["y"]).mean()),
                         "frame_acc": float((flab == c["y"]).mean()),
                         "video_pred": names[int(prob.mean(0).argmax())],
                         "pred_share": {n: float((sm_pred == i).mean()) for i, n in enumerate(names)}})
            yw += [c["y"]] * len(prob); pw_raw += list(raw_pred); pw_s += list(sm_pred)
            fr_y += [c["y"]] * len(flab); fr_p += list(flab)
            if seed == SEEDS[0]:
                OUT.mkdir(parents=True, exist_ok=True)
                with open(OUT / f"{c['name']}_timeline.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["start_s", *names, "pred"])
                    for s, p in zip(c["start"], ps):
                        w.writerow([f"{s / TARGET_FPS:.1f}", *[f"{v:.4f}" for v in p], names[int(p.argmax())]])
        yw, pw_raw, pw_s = np.array(yw), np.array(pw_raw), np.array(pw_s)
        fr_y, fr_p = np.array(fr_y), np.array(fr_p)
        per_seed.append({
            "seed": seed,
            "window_acc_raw": float((pw_raw == yw).mean()),
            "window_acc": float((pw_s == yw).mean()),
            "frame_acc": float((fr_p == fr_y).mean()),
            "video_acc": float(np.mean([r["label"] == r["video_pred"] for r in rows])),
            "confusion_windows": confusion(yw, pw_s, len(names)).tolist(),
            "videos": rows,
        })
        print(f"seed {seed}: window acc raw {per_seed[-1]['window_acc_raw']:.3f} | smoothed {per_seed[-1]['window_acc']:.3f} "
              f"| frame {per_seed[-1]['frame_acc']:.3f} | video {per_seed[-1]['video_acc']:.3f}")

    def ms(key):
        v = [s[key] for s in per_seed]
        return float(np.mean(v)), float(np.std(v, ddof=1))

    summary = {k: ms(k) for k in ["window_acc_raw", "window_acc", "frame_acc", "video_acc"]}
    cm = np.sum([s["confusion_windows"] for s in per_seed], axis=0)
    vids = {}
    for s in per_seed:
        for r in s["videos"]:
            vids.setdefault(r["video"], []).append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(
        {"setup": {"data": "refined_body_2s", "model": MODEL, "smooth": SMOOTH, "seeds": SEEDS,
                   "epochs": p3.EPOCHS, "train_windows": int(len(X)), "rejected_test_clips": rejected},
         "summary": summary, "confusion_windows_3seeds": cm.tolist(), "labels": names,
         "per_seed": per_seed}, indent=2))

    lines = ["# Final test result", "",
             f"Setup: refined keypoints, body features, 2 s windows, {MODEL.upper()}, {p3.EPOCHS} epochs (last epoch), "
             f"smoothing k = {SMOOTH}; trained on all 15 training videos ({len(X)} windows); seeds {SEEDS}.",
             (f"Test: {len(test)} clips cut from one self-filmed video (scripts/p10_self_test.py); "
              "the person, room and camera are not in the training data." if args.self_clips else
              f"Test: {len(test)} videos from channels not used in training; rejected before evaluation: {', '.join(rejected)}."), "",
             "| metric | mean ± std (3 seeds) |", "|---|---|"]
    for k, lab in [("frame_acc", "frame accuracy (smoothed)"), ("window_acc", "window accuracy (smoothed)"),
                   ("window_acc_raw", "window accuracy (no smoothing)"), ("video_acc", "video accuracy (mean probability)")]:
        lines.append(f"| {lab} | {summary[k][0]:.3f} ± {summary[k][1]:.3f} |")
    lines += ["", "Confusion matrix, smoothed windows, sum of 3 seeds (rows = true, columns = predicted):", "",
              "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for i, n in enumerate(names):
        lines.append(f"| **{n}** | " + " | ".join(str(v) for v in cm[i]) + " |")
    lines += ["", "Per video (mean of 3 seeds):", "",
              "| video | windows | frame acc | window acc | predicted share (jj / lunge / squat) | video prediction |",
              "|---|---|---|---|---|---|"]
    for v, rs in vids.items():
        share = " / ".join(f"{np.mean([r['pred_share'][n] for r in rs]):.2f}" for n in names)
        preds = ", ".join(sorted(set(r["video_pred"] for r in rs)))
        lines.append(f"| {v} | {rs[0]['windows']} | {np.mean([r['frame_acc'] for r in rs]):.2f} | "
                     f"{np.mean([r['window_acc'] for r in rs]):.2f} | {share} | {preds} |")
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
