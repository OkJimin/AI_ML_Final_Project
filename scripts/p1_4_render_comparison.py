"""
Step 4. 후처리 전/후 비교 영상 만들기

한 화면에 4개 패널을 나란히 그린다.
  [원본 영상 + 2D 관절] [Raw 3D] [Height-corrected 3D] [Refined 3D]
- 3D 패널은 같은 시점(약간 위/옆에서 본 시점)으로 투영하고 바닥 격자를 함께 그린다.
- 바닥(y=0) 아래로 내려간 관절은 빨간 점으로 표시한다.

출력: results/<name>_compare.mp4, results/<name>_frame_problem.png, results/<name>_frame_motion.png
실행: python scripts/p1_4_render_comparison.py
"""

import os
import sys
from glob import glob

import cv2
import numpy as np
import imageio.v2 as imageio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.motion import load_full_timeline, POSE_CONNECTIONS

RAW_DIR = os.path.join(ROOT, "data", "raw_keypoints")
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
PROC_DIR = os.path.join(ROOT, "data", "processed")
RES_DIR = os.path.join(ROOT, "results")

PW, PH = 420, 620                      # 패널 크기 (pixel)
PX_PER_M = 230                         # 3D -> 화면 배율
GROUND_PX = PH - 70                    # 화면에서 바닥(y=0) 위치
AZIM, ELEV = np.radians(35), np.radians(12)

BG = (250, 250, 250)
COL = {"raw": (166, 160, 154), "target": (0, 116, 227), "refined": (232, 115, 26)}   # BGR
LEFT_SIDE = {11, 13, 15, 23, 25, 27, 29, 31}


def project(pts):
    """(N,3) world -> (N,2) 화면 좌표. y축 회전(azimuth) 후 x축 회전(elevation), 정사영."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    x1 = x * np.cos(AZIM) + z * np.sin(AZIM)
    z1 = -x * np.sin(AZIM) + z * np.cos(AZIM)
    y2 = y * np.cos(ELEV) - z1 * np.sin(ELEV)
    return np.stack([PW / 2 + x1 * PX_PER_M, GROUND_PX - y2 * PX_PER_M], axis=1)


def draw_ground(img):
    for v in np.arange(-1.2, 1.21, 0.3):
        for a, b in (([v, 0, -1.2], [v, 0, 1.2]), ([-1.2, 0, v], [1.2, 0, v])):
            p = project(np.array([a, b])).astype(int)
            cv2.line(img, tuple(p[0]), tuple(p[1]), (215, 215, 215), 1, cv2.LINE_AA)


def draw_skeleton(img, pts2d, color, below=None, alpha=1.0):
    layer = img.copy()
    for a, b in POSE_CONNECTIONS:
        c = tuple(int(v * 0.75) for v in color) if a in LEFT_SIDE else color   # 왼쪽은 조금 어둡게
        cv2.line(layer, tuple(pts2d[a].astype(int)), tuple(pts2d[b].astype(int)), c, 4, cv2.LINE_AA)
    for j in range(11, 33):
        bad = below is not None and below[j]
        cv2.circle(layer, tuple(pts2d[j].astype(int)), 6 if bad else 4,
                   (40, 40, 220) if bad else (60, 60, 60), -1, cv2.LINE_AA)
    head = pts2d[0].astype(int)
    cv2.circle(layer, tuple(head), 14, color, 3, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, img)


def title(img, text, sub=None):
    cv2.putText(img, text, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 110), 1, cv2.LINE_AA)


def panel_3d(seq_frame, name, sub, color, ground=True, missing=False, last=None):
    img = np.full((PH, PW, 3), BG, np.uint8)
    if ground:
        draw_ground(img)
    title(img, name, sub)
    if missing:
        if last is not None:
            draw_skeleton(img, project(last), color, alpha=0.25)
        cv2.putText(img, "NO DETECTION", (PW // 2 - 105, PH // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (40, 40, 220), 2, cv2.LINE_AA)
        return img
    below = seq_frame[:, 1] < -0.01 if ground else None
    draw_skeleton(img, project(seq_frame), color, below)
    return img


def panel_video(frame, uv, detected):
    h, w = frame.shape[:2]
    s = min(PW / w, (PH - 70) / h)
    small = cv2.resize(frame, (int(w * s), int(h * s)))
    img = np.full((PH, PW, 3), BG, np.uint8)
    ox, oy = (PW - small.shape[1]) // 2, 70 + (PH - 70 - small.shape[0]) // 2
    img[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    if detected:
        p = uv * s + np.array([ox, oy])
        for a, b in POSE_CONNECTIONS:
            cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (80, 220, 80), 2, cv2.LINE_AA)
    title(img, "Input video", "2D landmarks")
    return img


def render(npz_path):
    label = os.path.basename(os.path.dirname(npz_path))
    base = os.path.splitext(os.path.basename(npz_path))[0]
    tl = load_full_timeline(npz_path)
    raw = np.load(os.path.join(PROC_DIR, label, f"{base}_raw.npy"))
    tgt = np.load(os.path.join(PROC_DIR, label, f"{base}_target.npy"))
    ref = np.load(os.path.join(PROC_DIR, label, f"{base}_refined.npy"))

    # 검출 프레임 번호 -> raw/target 인덱스
    idx_of = {f: i for i, f in enumerate(np.where(tl["detected"])[0])}
    raw_show = raw.copy()
    raw_show[:, :, 1] += 0.95            # 원본은 바닥 정보가 없어 골반을 화면 중간 높이에 띄워 표시

    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, label, f"{base}.mp4"))
    out_path = os.path.join(RES_DIR, f"{base}_compare.mp4")
    writer = imageio.get_writer(out_path, fps=tl["fps"], codec="libx264", quality=7, macro_block_size=1)
    frames_rgb = []
    last_raw = last_tgt = None
    for t in range(len(ref)):
        ok, frame = cap.read()
        if not ok:
            break
        i = idx_of.get(t)
        det = i is not None
        pv = panel_video(frame, tl["uv"][t], det)
        pr = panel_3d(raw_show[i] if det else None, "Raw", "hip-centered, no ground", COL["raw"],
                      ground=False, missing=not det, last=last_raw)
        pt = panel_3d(tgt[i] if det else None, "Height-corrected", "feet snapped to y=0 per frame",
                      COL["target"], missing=not det, last=last_tgt)
        pf = panel_3d(ref[t], "Refined", "filtered, fixed bones, feet on ground", COL["refined"])
        if det:
            last_raw, last_tgt = raw_show[i], tgt[i]
        canvas = np.concatenate([pv, pr, pt, pf], axis=1)
        cv2.putText(canvas, f"t = {t / tl['fps']:.2f} s", (PW * 4 - 150, PH - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        writer.append_data(rgb)
        frames_rgb.append(rgb)
    writer.close()
    cap.release()

    # 대표 장면 2개 (PPT용)
    #  problem : 원본의 다리 뼈 길이가 평소와 가장 크게 달라진 순간 (추출 오류가 가장 심한 장면)
    #  motion  : 점프가 있으면 가장 높이 뜬 순간, 없으면 골반이 가장 낮은 순간(스쿼트/런지 최저점)
    n = len(frames_rgb)
    det_frames = np.where(tl["detected"])[0]
    leg = sum(np.linalg.norm(raw[:, c] - raw[:, p], axis=1) for p, c in ((23, 25), (25, 27), (24, 26), (26, 28)))
    problem = int(det_frames[np.argmax(np.abs(leg - np.median(leg)))])
    low_foot = ref[:n, [29, 30, 31, 32], 1].min(axis=1)
    hip = (ref[:n, 23, 1] + ref[:n, 24, 1]) / 2
    motion = int(np.argmax(low_foot)) if low_foot.max() > 0.02 else int(np.argmin(hip))
    for tag, k in (("problem", problem), ("motion", motion)):
        imageio.imwrite(os.path.join(RES_DIR, f"{base}_frame_{tag}.png"), frames_rgb[min(k, n - 1)])
    print(f"[render] {base}: {n} frames -> {out_path} (problem t={problem / tl['fps']:.2f}s, "
          f"motion t={motion / tl['fps']:.2f}s)")


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    for path in sorted(glob(os.path.join(RAW_DIR, "**", "*.npz"), recursive=True)):
        render(path)


if __name__ == "__main__":
    main()
