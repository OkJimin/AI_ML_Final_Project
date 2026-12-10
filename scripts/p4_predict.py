"""
Predict the action of one clip with a checkpoint from p3_train_mlp.py.

    python scripts/p4_predict.py data/processed/squat/squat_01_refined.npy
    python scripts/p4_predict.py <clip>.npy --ckpt checkpoints/final_refined_body_2s_gru.pth --smooth 5 --view

The input must be the same version (raw / target / refined) the checkpoint was
trained on; the matching <video>_info.json next to it gives the fps (30 if absent).

Prints the per-window timeline (1 s windows every 0.5 s) and the clip-level
prediction (mean of window probabilities), saves the timeline as CSV and the
keypoints as a Unity CSV in data/output/. --view plays the clip in viser.
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import csv
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p2_create_dataset import prepare, TARGET_FPS  # noqa: E402
from p3_train_mlp import build_model                        # noqa: E402
from p5_smoothing import smooth_windows                     # noqa: E402

DEFAULT_CKPT = ROOT / "checkpoints" / "final_refined_body_2s_gru.pth"   # trained on all 15 videos (p6_final_test.py)
DEFAULT_SMOOTH = 5     # average over 5 neighbouring windows (see results/classification/SUMMARY.md, section 6)
OUTPUT_DIR = ROOT / "data" / "output"


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model"], ckpt["seq_len"], ckpt["n_features"], len(ckpt["labels"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def predict(path, ckpt_path=DEFAULT_CKPT, device=None, smooth=DEFAULT_SMOOTH):
    """Returns (motion@30fps, window probabilities (N, C), window start times (s), label names)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, device)
    names = [k for k, _ in sorted(ckpt["labels"].items(), key=lambda kv: kv[1])]

    path = Path(path)
    stem = path.stem.rsplit("_", 1)[0] if path.stem.endswith(("_raw", "_target", "_refined")) else path.stem
    info = path.parent / f"{stem}_info.json"
    fps = json.loads(info.read_text())["fps"] if info.exists() else TARGET_FPS

    X, motion, starts = prepare(path, fps, ckpt["meta"]["features"], return_starts=True,
                                seq_len=ckpt["seq_len"])
    if len(X) == 0:
        raise ValueError("Clip is shorter than one window.")
    mean = torch.tensor(ckpt["mean"], dtype=torch.float32, device=device)
    std = torch.tensor(ckpt["std"], dtype=torch.float32, device=device)
    with torch.no_grad():
        prob = torch.softmax(model((torch.from_numpy(X).to(device) - mean) / std), dim=1).cpu().numpy()
    prob = smooth_windows(prob, np.asarray(starts), smooth)
    return motion, prob, starts / TARGET_FPS, names


def export_unity_csv(motion, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
        for t, pts in enumerate(motion):
            for j, (x, y, z) in enumerate(pts):
                w.writerow([t, j, f"{x:.6f}", f"{y:.6f}", f"{z:.6f}", 1.0])
    print(f"Unity CSV saved: {output_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="(T, 33, 3) .npy keypoint file")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--view", action="store_true", help="play in the viser 3D viewer")
    ap.add_argument("--smooth", type=int, default=DEFAULT_SMOOTH,
                    help="average each window with its k neighbours (1 = off)")
    args = ap.parse_args()

    motion, prob, start_s, names = predict(args.input, args.ckpt, smooth=args.smooth)
    avg = prob.mean(0)
    label = names[int(avg.argmax())]

    print(f"\nInput: {args.input.name}  ({len(motion)} frames @30fps, {len(prob)} windows)")
    print("\nTimeline (window start -> prediction):")
    for i, p in enumerate(prob):
        t = start_s[i]
        print(f"  {t:6.1f}s  {names[int(p.argmax())]:<13} {p.max():.2f}")
    print("\nClip probabilities:")
    for n, p in zip(names, avg):
        print(f"  {n:<13} {p:.4f}")
    print(f"\nPredicted action: {label}")

    stem = args.input.stem
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / f"{stem}_timeline.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", *names, "pred"])
        for i, p in enumerate(prob):
            w.writerow([f"{start_s[i]:.1f}", *[f"{v:.4f}" for v in p], names[int(p.argmax())]])
    export_unity_csv(motion, OUTPUT_DIR / f"{stem}_{label}.csv")

    if args.view:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=30)
        vis.server.gui.add_text("Predicted Action", initial_value=label, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(avg.max()), disabled=True)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
