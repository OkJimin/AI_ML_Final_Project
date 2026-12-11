"""
Self-filmed test video: keypoints -> four single-class test clips.

    python scripts/p10_self_test.py              # slice + post-process (keypoints are in the repo)
    python scripts/p10_self_test.py --extract    # first re-extract keypoints from data/self_videos/self_01.mp4
    python scripts/p6_final_test.py --self       # evaluate the frozen setup on these clips

One 47 s phone video (1080x1920, 24 fps, filmed 2026-12-11 indoors, winter jacket): the author does
jumping jacks, squats seen from the side, lunges (side view), then squats facing the camera, in one take.
The video itself is not in the repository; its keypoints are (data/self_keypoints/self_01.npz).

The class segments below were decided from the frames and the motion curves (wrist height,
knee angles, ankle gaps) on 2026-12-12, before any model prediction on this video, with the same
rule as data/segments.json. Walking in (0-3.8 s) and walking to the camera (44 s-) are not used.
Correction (2026-12-12, after the first evaluation): 19-26 s was first labelled as lunges facing the
camera; the author, who performed it, says it is squats filmed from the side (both knees bend together,
the feet look staggered only because of the side view). The labels follow what was performed.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

VIDEO = ROOT / "data" / "self_videos" / "self_01.mp4"
KEYPOINTS = ROOT / "data" / "self_keypoints" / "self_01.npz"
CLIP_DIR = ROOT / "data" / "self_keypoints"
OUT_DIR = ROOT / "data" / "self_processed"

# name: (class, start s, end s, what happens)
CLIPS = {
    "jumping_jack_s01": ("jumping_jack", 3.8, 18.6,
                         "front view; arms and feet held open for < 1 s at about 10.5 s"),
    "squat_s01": ("squat", 19.0, 26.0,
                  "side / three-quarter view, hands at the chest, knee ~105 deg; stands 25.2-27 s"),
    "lunge_s01": ("lunge", 26.0, 36.3,
                  "side view, alternating static lunges, knee 50-75 deg"),
    "squat_s02": ("squat", 36.5, 44.0,
                  "front view, hands at the chest, shallow squats (knee ~120 deg)"),
}


def hide_face(img, pts, cells=8):
    """Pixelate a circle over the face, in place. pts: (33, 3) image landmarks (x, y normalised, visibility).
    Used for every picture of this video (report figure, demo)."""
    import cv2
    h, w = img.shape[:2]
    xy = pts[:, :2] * (w, h)
    face = [j for j in range(11) if pts[j, 2] > 0.2] or [0]
    cx, cy = xy[face].mean(0)
    neck = (xy[11] + xy[12]) / 2
    r = max(0.75 * np.linalg.norm(xy[0] - neck), 1.0 * np.linalg.norm(xy[7] - xy[8]), 0.02 * h)
    x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
    x1, y1 = int(min(w, cx + r)), int(min(h, cy + r))
    if x1 <= x0 or y1 <= y0:
        return img
    roi = img[y0:y1, x0:x1]
    n = cells                                                          # mosaic cells across the face
    small = cv2.resize(roi, (n, n), interpolation=cv2.INTER_AREA)
    mosaic = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    roi[mask] = mosaic[mask]
    return img


def slice_clip(src, dst, start_s, end_s):
    d = np.load(src)
    fps = float(d["fps"])
    a, b = int(round(start_s * fps)), int(round(end_s * fps))
    out = {}
    for key in ("data", "image"):
        rows = d[key]
        keep = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)].copy()
        keep[:, 0] -= a
        out[key] = keep
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **out, fps=fps, width=d["width"], height=d["height"], total_frames=b - a)
    return b - a, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true", help="re-extract keypoints from the video first")
    args = ap.parse_args()
    if args.extract or not KEYPOINTS.exists():
        from p1_create_raw_keypoints import extract_3d_keypoints
        extract_3d_keypoints(str(VIDEO), str(KEYPOINTS))

    from p1_2_post_processing import process_file
    for name, (cls, a, b, note) in CLIPS.items():
        dst = CLIP_DIR / cls / f"{name}.npz"
        n, fps = slice_clip(KEYPOINTS, dst, a, b)
        print(f"{name}: {a:.1f}-{b:.1f} s, {n} frames @ {fps:.0f} fps  ({note})")
        process_file(str(dst), str(OUT_DIR))


if __name__ == "__main__":
    main()
