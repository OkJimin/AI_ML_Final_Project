"""
Figures for the report slides (results/report_figures/). Needs the source videos locally for the
frame pictures (data/raw_videos, data/test_videos) and results/demo/demo.mp4.

    python scripts/p9_report_figures.py
"""

from pathlib import Path
import json
import subprocess
import shutil
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import SEGMENTS   # noqa: E402

OUT = ROOT / "results" / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)
for f in ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"]:
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"jumping_jack": "#F28E2B", "lunge": "#4E79A7", "squat": "#59A14F"}
KO = {"jumping_jack": "점핑잭", "lunge": "런지", "squat": "스쿼트"}
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]


def image_landmarks(npz):
    d = np.load(npz)
    sk = {}
    for r in d["image"]:
        sk.setdefault(int(r[0]), np.zeros((33, 3)))[int(r[1])] = (r[2], r[3], r[5])
    return sk


def frame_with_skeleton(video, npz, pick, color):
    """pick(skeletons) -> frame index; returns the frame (BGR) with the skeleton drawn."""
    sk = image_landmarks(npz)
    f = pick(sk)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    cap.release()
    h, w = img.shape[:2]
    p = sk[f]
    bgr = tuple(int(color[i:i + 2], 16) for i in (5, 3, 1))
    for a, b in EDGES:
        if p[a, 2] > 0.5 and p[b, 2] > 0.5:
            cv2.line(img, (int(p[a, 0] * w), int(p[a, 1] * h)), (int(p[b, 0] * w), int(p[b, 1] * h)),
                     bgr, max(2, w // 200), cv2.LINE_AA)
    return img, f


def crop_person(img, sk_frame, pad=0.12, aspect=1.0):
    h, w = img.shape[:2]
    pts = sk_frame[sk_frame[:, 2] > 0.5][:, :2]
    x0, y0 = np.clip(pts.min(0) - pad, 0, 1)
    x1, y1 = np.clip(pts.max(0) + pad, 0, 1)
    cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
    hh = max((x1 - x0) * w * aspect, (y1 - y0) * h) / 2          # portrait crop: height = aspect x width
    hw = hh / aspect
    a, b = int(max(0, cy - hh)), int(min(h, cy + hh))
    c, d = int(max(0, cx - hw)), int(min(w, cx + hw))
    return img[a:b, c:d]


def mid(sk, lo=0.2, hi=0.8):
    keys = sorted(sk)
    return keys[int(len(keys) * lo):int(len(keys) * hi)]


def fig_class_examples():
    rows = [("squat", "squat_03", lambda sk: max(mid(sk), key=lambda f: sk[f][23, 1] + sk[f][24, 1])),
            ("lunge", "lunge_02", lambda sk: max(mid(sk), key=lambda f: sk[f][23, 1] + sk[f][24, 1])),
            ("jumping_jack", "jumping_jack_03", lambda sk: min(mid(sk), key=lambda f: sk[f][15, 1] + sk[f][16, 1]))]
    fig, axs = plt.subplots(1, 3, figsize=(9, 4.4))
    for ax, (cls, clip, pick) in zip(axs, rows):
        npz = ROOT / "data" / "raw_keypoints" / cls / f"{clip}.npz"
        img, f = frame_with_skeleton(ROOT / "data" / "raw_videos" / cls / f"{clip}.mp4", npz, pick, COL[cls])
        img = crop_person(img, image_landmarks(npz)[f], aspect=1.35)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{KO[cls]} ({clip})", color=COL[cls], fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "class_examples.png", dpi=200)


def fig_foot_features():
    d = np.load(ROOT / "data" / "dataset" / "refined_body_2s" / "all.npz")
    X, y = d["X"], d["y"]
    labels = json.loads((ROOT / "data" / "dataset" / "refined_body_2s" / "labels.json").read_text())
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    side, fb = X[:, :, 107].max(1), X[:, :, 108].max(1)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, v, title in [(axs[0], fb, "두 발의 앞뒤 거리 (몸 기준)"), (axs[1], side, "두 발의 좌우 거리 (몸 기준)")]:
        data = [v[y == i] for i in range(len(names))]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
        for patch, n in zip(bp["boxes"], names):
            patch.set_facecolor(COL[n]); patch.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color("black")
        ax.set_xticks(range(1, len(names) + 1), [KO[n] for n in names])
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("2초 구간 안의 최댓값 (몸 크기 기준)", fontsize=10)
        for i, arr in enumerate(data, 1):
            ax.text(i, np.median(arr), f" {np.median(arr):.2f}", va="bottom", ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "foot_features.png", dpi=200)


def fig_segments():
    clips = []
    for cls in ["squat", "lunge", "jumping_jack"]:
        for i in range(1, 6):
            name = f"{cls}_{i:02d}"
            info = json.loads((ROOT / "data" / "processed" / cls / f"{name}_info.json").read_text())
            dur = info["total_frames"] / info["fps"]
            clips.append((cls, name, dur, SEGMENTS.get(name, {}).get("segments", [[0, dur]])))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k, (cls, name, dur, segs) in enumerate(clips[::-1]):
        ax.barh(k, dur, color="#D9D9D9", height=0.62)
        for a, b in segs:
            ax.barh(k, min(b, dur) - a, left=a, color=COL[cls], height=0.62)
    ax.set_yticks(range(len(clips)), [c[1] for c in clips[::-1]], fontsize=10)
    ax.set_xlabel("영상 시간 (초)")
    ax.set_title("색 = 학습에 쓴 운동 구간, 회색 = 운동이 아닌 2초 이상 구간 (제외)", fontsize=11)
    ax.set_xlim(0, max(c[2] for c in clips) + 1)
    fig.tight_layout()
    fig.savefig(OUT / "segments.png", dpi=200)


def imwrite(path, img):
    cv2.imencode(Path(path).suffix, img)[1].tofile(str(path))


def demo_frames(times, name, crop_video=True):
    exe = shutil.which("ffmpeg")
    imgs = []
    for t in times:
        tmp = OUT / f"_tmp_{t}.png"
        subprocess.run([exe, "-loglevel", "error", "-y", "-ss", str(t), "-i", str(ROOT / "results" / "demo" / "demo.mp4"),
                        "-frames:v", "1", str(tmp)], check=True)
        img = cv2.imdecode(np.fromfile(str(tmp), np.uint8), cv2.IMREAD_COLOR)   # non-ASCII path safe
        tmp.unlink()
        imgs.append(img)
    if len(imgs) == 1:
        imwrite(OUT / name, imgs[0])
    else:
        imwrite(OUT / name, np.hstack([i[52:644, 180:780] if crop_video else i for i in imgs]))


def fig_jj05_views():
    cls, clip = "jumping_jack", "jumping_jack_05"
    npz = ROOT / "data" / "raw_keypoints" / cls / f"{clip}.npz"
    video = ROOT / "data" / "raw_videos" / cls / f"{clip}.mp4"
    fps = float(np.load(npz)["fps"])
    open_pose = lambda lo, hi: (lambda sk: min([f for f in sk if lo * fps <= f <= hi * fps],
                                                key=lambda f: sk[f][15, 1] + sk[f][16, 1]))
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.6))
    for ax, (lo, hi, title) in zip(axs, [(3, 14, "정면 구간 (맞힘)"), (16, 40, "측면 구간 (런지로 오분류)")]):
        img, f = frame_with_skeleton(video, npz, open_pose(lo, hi), COL[cls])
        img = crop_person(img, image_landmarks(npz)[f], pad=0.15)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}, {f / fps:.1f}초", fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "jj05_views.png", dpi=200)


def fig_self_test():
    """Self-filmed video: one frame per part (skeleton) + true segments vs GRU predictions (seed 42)."""
    import csv
    from p10_self_test import CLIPS, VIDEO, KEYPOINTS, hide_face
    fps = float(np.load(KEYPOINTS)["fps"])
    low = lambda lo, hi: (lambda sk: max([f for f in sk if lo * fps <= f <= hi * fps],
                                         key=lambda f: sk[f][23, 1] + sk[f][24, 1]))
    arms_up = lambda lo, hi: (lambda sk: min([f for f in sk if lo * fps <= f <= hi * fps],
                                             key=lambda f: sk[f][15, 1] + sk[f][16, 1]))
    panels = [("jumping_jack", arms_up(4, 10), "점핑잭 (정면)"),
              ("squat", low(19.5, 25.5), "스쿼트 (측면)"),
              ("lunge", low(27, 36), "런지 (측면)"),
              ("squat", low(36.5, 44), "스쿼트 (정면)")]
    fig = plt.figure(figsize=(10, 5.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[3.2, 1])
    for k, (cls, pick, title) in enumerate(panels):
        img, f = frame_with_skeleton(VIDEO, KEYPOINTS, pick, COL[cls])
        hide_face(img, image_landmarks(KEYPOINTS)[f])                   # the author's face is not shown
        img = crop_person(img, image_landmarks(KEYPOINTS)[f], pad=0.08, aspect=1.35)
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title}\n{f / fps:.1f}초", fontsize=11)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, :])
    for name, (cls, a, b, _) in CLIPS.items():
        ax.barh(1, b - a, left=a, color=COL[cls], height=0.7)
        with open(ROOT / "results" / "final_test_self" / f"{name}_timeline.csv") as fh:
            for r in csv.DictReader(fh):
                c = a + float(r["start_s"]) + 1.0                       # window centre
                ax.barh(0, 0.5, left=c - 0.25, color=COL[r["pred"]], height=0.7)
    ax.set_yticks([1, 0], ["실제", "예측 (GRU)"])
    ax.set_xlim(0, 47)
    ax.set_xlabel("영상 시간 (초)   주황 = 점핑잭, 파랑 = 런지, 초록 = 스쿼트, 빈칸 = 운동 아님 / 창 없음")
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    fig.savefig(OUT / "self_test.png", dpi=200)


if __name__ == "__main__":
    if sys.argv[1:] == ["--self"]:          # only the self-filmed figure
        fig_self_test()
        sys.exit()
    fig_class_examples()
    fig_foot_features()
    fig_segments()
    fig_jj05_views()
    # demo: title 4 s, then parts of 12, 19.4, 14, 12.5, 8, 12, 7, 7.8 s (p7_demo_video.PARTS)
    demo_frames([9.0], "demo_correct.png", crop_video=False)
    demo_frames([92.4], "demo_wrong.png", crop_video=False)
    demo_frames([73.8, 80.2, 86.2, 92.4], "squat_t03_failures.png")
    fig_self_test()
    print("saved to", OUT)
