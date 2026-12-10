"""
Confusion-matrix figures for the report (same output as the template's sklearn snippet, drawn with
matplotlib so that sklearn is not needed).

    python scripts/p8_figures.py

    results/confusion_matrix.png            final model (GRU): cross-validation | test, side by side
    results/confusion_matrix_baseline.png   baseline MLP vs final GRU, cross-validation and test
Counts are windows (2 s), summed over the 3 seeds; test windows are smoothed (k = 5).
"""

from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
NAMES = ["jumping_jack", "lunge", "squat"]
SHOW = ["Jumping jack", "Lunge", "Squat"]


def cv_cm(model):
    cm = 0
    for suf in ["", "_s1", "_s2"]:
        d = json.loads((RES / "classification" / f"cv_refined_body_2s_{model}{suf}.json").read_text())
        cm = cm + np.array(d["confusion"] if "confusion" in d else d["confusion_matrix"])
    return cm


def test_cm(folder):
    return np.array(json.loads((RES / folder / "results.json").read_text())["confusion_windows_3seeds"])


def draw(ax, cm, title):
    rate = cm / cm.sum(1, keepdims=True)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=10,
                    color="white" if rate[i, j] > 0.6 else "black")
    ax.set_xticks(range(3), SHOW)
    ax.set_yticks(range(3), SHOW)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f"{title}\nwindow accuracy {acc:.3f}", fontsize=11)


def main():
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    draw(axs[0], cv_cm("gru"), "Final GRU - 5-fold CV (15 training videos)")
    draw(axs[1], test_cm("final_test"), "Final GRU - test (6 unseen videos)")
    fig.tight_layout()
    fig.savefig(RES / "confusion_matrix.png", dpi=160)

    fig, axs = plt.subplots(2, 2, figsize=(10, 9))
    draw(axs[0, 0], cv_cm("mlp"), "Baseline MLP - CV")
    draw(axs[0, 1], cv_cm("gru"), "Final GRU - CV")
    draw(axs[1, 0], test_cm("final_test_mlp"), "Baseline MLP - test")
    draw(axs[1, 1], test_cm("final_test"), "Final GRU - test")
    fig.tight_layout()
    fig.savefig(RES / "confusion_matrix_baseline.png", dpi=160)
    print("Saved", RES / "confusion_matrix.png", "and", RES / "confusion_matrix_baseline.png")


if __name__ == "__main__":
    main()
