"""
Step 3. 모션 데이터 품질 분석 (후처리 전/후 비교)

지표
  Detection (%)       : 사람을 검출한 프레임 비율
  Jitter (m/s^2)      : 주요 관절의 평균 가속도 크기 -> 클수록 덜덜 떨림
  Bone length CV (%)  : 팔/다리 뼈 길이의 변동계수 -> 실제 뼈 길이는 일정해야 하므로 0이 이상적
  L/R flip (%)        : 좌우 다리가 뒤바뀐 것으로 의심되는 프레임 비율
  Clamped (%)         : 바닥 아래로 내려가 0으로 잘린 관절 값의 비율 (높이 보정 단계)
  Jumps / Max air (cm): 두 발이 모두 바닥에서 떨어진 횟수와 최대 높이 -> 점프가 표현되는지

출력: results/metrics.csv, results/metrics_by_class.csv, results/<name>_analysis.png, results/metrics_summary.png
실행: python scripts/p1_3_analyze_motion.py
"""

import os
import sys
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.motion import (load_full_timeline, jitter, bone_length_cv, lr_flip_rate,
                          flight_stats, MAJOR_BONES)

RAW_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROC_DIR = os.path.join(ROOT, "data", "processed")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)

C_RAW, C_TGT, C_REF = "#9AA0A6", "#E37400", "#1A73E8"
JOINT_NAMES = {11: "L shoulder", 12: "R shoulder", 13: "L elbow", 14: "R elbow", 15: "L wrist",
               16: "R wrist", 17: "L pinky", 18: "R pinky", 19: "L index", 20: "R index",
               21: "L thumb", 22: "R thumb", 23: "L hip", 24: "R hip", 25: "L knee",
               26: "R knee", 27: "L ankle", 28: "R ankle"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def analyze(npz_path):
    label = os.path.basename(os.path.dirname(npz_path))
    base = os.path.splitext(os.path.basename(npz_path))[0]
    tl = load_full_timeline(npz_path)
    fps = tl["fps"]
    frames = np.where(tl["detected"])[0]                  # 검출된 프레임 번호
    raw = np.load(os.path.join(PROC_DIR, label, f"{base}_raw.npy"))
    tgt = np.load(os.path.join(PROC_DIR, label, f"{base}_target.npy"))
    ref = np.load(os.path.join(PROC_DIR, label, f"{base}_refined.npy"))

    # 높이 보정에서 0으로 잘린 값 비율
    foot = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
    clamped = ((raw[:, :, 1] - foot[:, None]) < 0).mean() * 100

    det = tl["detected"].mean() * 100
    rows = [
        dict(video=base, label=label, stage="Raw", detection=det,
             jitter=jitter(raw, fps, frames), bone_cv=bone_length_cv(raw),
             lr_flip=lr_flip_rate(raw), clamped=np.nan, jumps=np.nan, max_air=np.nan),
        dict(video=base, label=label, stage="Height-corrected", detection=det,
             jitter=jitter(tgt, fps, frames), bone_cv=bone_length_cv(tgt),
             lr_flip=lr_flip_rate(tgt), clamped=clamped, **flight_stats(tgt)),
        dict(video=base, label=label, stage="Refined", detection=100.0,
             jitter=jitter(ref, fps), bone_cv=bone_length_cv(ref),
             lr_flip=lr_flip_rate(ref), clamped=0.0, **flight_stats(ref)),
    ]

    # ---------------- 그래프 4개 ----------------
    t_all = np.arange(len(ref)) / fps
    t_det = frames / fps
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.6))
    fig.suptitle(f"{label}  |  {base}", fontsize=12, fontweight="bold")

    # (a) 검출 여부 + 다리 visibility
    a = ax[0, 0]
    leg_vis = tl["vis"][:, [25, 26, 27, 28]].mean(axis=1)
    a.plot(t_all, leg_vis, color=C_RAW, lw=1.2, label="leg visibility (mean)")
    miss = ~tl["detected"]
    if miss.any():
        a.fill_between(t_all, 0, 1, where=miss, color="#D93025", alpha=0.25, step="mid",
                       label="no detection")
    a.set(title="(a) Detection & visibility", xlabel="time (s)", ylim=(0, 1.05))
    a.legend(loc="lower right", fontsize=8)

    # (b) 떨림: 가장 많이 떨리는 관절의 높이(골반 기준)를 가장 심한 3초 구간만 확대
    a = ax[0, 1]
    body = [11, 12, 13, 14, 15, 16, 25, 26, 27, 28]                               # 주요 관절만
    acc = np.linalg.norm(raw[2:] - 2 * raw[1:-1] + raw[:-2], axis=-1)[:, body]
    k = int(np.argmax(acc.mean(axis=0)))
    j = body[k]
    center = t_det[1 + int(np.argmax(acc[:, k]))]
    lo, hi = max(0, center - 1.5), center + 1.5
    hip_ref = (ref[:, 23] + ref[:, 24]) / 2
    m_det = (t_det >= lo) & (t_det <= hi)
    m_all = (t_all >= lo) & (t_all <= hi)
    a.plot(t_det[m_det], raw[m_det, j, 1], "o-", ms=2.5, color=C_RAW, lw=1.0, label="raw")
    a.plot(t_all[m_all], ref[m_all, j, 1] - hip_ref[m_all, 1], color=C_REF, lw=1.8, label="refined")
    a.set(title=f"(b) Jitter: {JOINT_NAMES[j]} height (hip-relative, zoom)", xlabel="time (s)", ylabel="m")
    a.legend(loc="best", fontsize=8)

    # (c) 뼈 길이
    a = ax[1, 0]
    for name, ls in (("L thigh", "-"), ("L shank", "--")):
        p, c = MAJOR_BONES[name]
        a.plot(t_det, np.linalg.norm(raw[:, c] - raw[:, p], axis=1) * 100, ls, color=C_RAW, lw=1.2,
               label=f"{name} raw")
        a.plot(t_all, np.linalg.norm(ref[:, c] - ref[:, p], axis=1) * 100, ls, color=C_REF, lw=1.6,
               label=f"{name} refined")
    a.set(title="(c) Bone length over time", xlabel="time (s)", ylabel="cm")
    a.legend(fontsize=8, ncol=2)

    # (d) 골반 높이 (바닥 기준)
    a = ax[1, 1]
    a.plot(t_det, (tgt[:, 23, 1] + tgt[:, 24, 1]) / 2, color=C_TGT, lw=1.4, label="height-corrected")
    a.plot(t_all, (ref[:, 23, 1] + ref[:, 24, 1]) / 2, color=C_REF, lw=1.6, label="refined")
    a.set(title="(d) Hip height above ground", xlabel="time (s)", ylabel="m")
    a.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RES_DIR, f"{base}_analysis.png"), dpi=200)
    plt.close(fig)
    return rows


STAGES = (("Raw", C_RAW), ("Height-corrected", C_TGT), ("Refined", C_REF))


def summary_plot(df):
    """동작(class)별 평균 막대 (동작당 영상이 여러 개면 최소~최대 범위를 오차 막대로)."""
    metrics = [("jitter", "Jitter (m/s²) ↓"), ("bone_cv", "Bone length CV (%) ↓  (refined: fixed)"),
               ("jumps", "Jumps detected per clip")]
    labels = sorted(df["label"].unique())
    fig, ax = plt.subplots(1, len(metrics), figsize=(14, 3.5))
    x = np.arange(len(labels))
    w = 0.26
    multi = df.groupby("label")["video"].nunique().max() > 1
    for k, (m, title) in enumerate(metrics):
        for s, (stage, col) in enumerate(STAGES):
            g = [df[(df.label == lb) & (df.stage == stage)][m] for lb in labels]
            mean = np.array([v.mean() for v in g])
            lo = np.array([v.min() for v in g])
            hi = np.array([v.max() for v in g])
            ok = ~np.isnan(mean)
            err = [mean[ok] - lo[ok], hi[ok] - mean[ok]] if multi else None   # 동작당 영상이 여러 개일 때만
            bars = ax[k].bar(x[ok] + (s - 1) * w, mean[ok], w, color=col, label=stage,
                             yerr=err, capsize=2, error_kw=dict(lw=0.8, ecolor="#555555"))
            ax[k].bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
        ax[k].set_xticks(x)
        ax[k].set_xticklabels([lb.replace("_", " ") for lb in labels], fontsize=9)
        ax[k].set_title(title, fontsize=10)
    ax[0].legend(fontsize=8)
    n = df["video"].nunique()
    sub = (f"Mean over clips per class (n = {n} clips), error bars = min–max" if multi
           else f"One clip per class (n = {n} clips)")
    fig.suptitle(sub, fontsize=9, color="#555555")
    fig.tight_layout()
    fig.savefig(os.path.join(RES_DIR, "metrics_summary.png"), dpi=200)
    plt.close(fig)


def class_table(df):
    """동작별 평균 지표 표 (PPT/README 용)."""
    cols = ["detection", "jitter", "bone_cv", "clamped", "jumps", "max_air"]
    t = df.groupby(["label", "stage"], sort=False)[cols].mean().reset_index()
    t.to_csv(os.path.join(RES_DIR, "metrics_by_class.csv"), index=False, float_format="%.3f")
    return t


def main():
    rows = []
    for path in sorted(glob(os.path.join(RAW_DIR, "**", "*.npz"), recursive=True)):
        rows += analyze(path)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "metrics.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 160)
    print(df.round(3).to_string(index=False))
    print("\n[class mean]")
    print(class_table(df).round(2).to_string(index=False))
    summary_plot(df)
    print(f"\nSaved figures to {RES_DIR}")


if __name__ == "__main__":
    main()
