"""
Build the action-recognition dataset from the post-processed keypoints.

    python scripts/p2_create_dataset.py --source refined --features body

--source   which version of data/processed/<class>/<video>_<source>.npy to use
           raw     : MediaPipe world joints (detected frames only)
           target  : height-corrected (Assignment 02 basic)
           refined : full 7-step refinement (Assignment 02 bonus)
--features xyz     : 33 joints x 3 as-is (template baseline, 99 dims)
           eng     : pelvis-centred, body-scale-normalised joints + joint angles
                     + leg layout features (see make_features)
           body    : like eng, but joints are turned into the body's own frame
                     (x = hip line, z = facing direction) and the feet layout is
                     measured against that frame: side-by-side (squat) vs
                     front-back (lunge), plus left/right knee & hip asymmetry
--seconds  window length in seconds (default 1); the folder name gets _<n>s

Every clip is resampled to 30 fps first, so one 30-frame window is always 1 s.
Windows where > 20 % of frames are unusable are dropped: person not detected,
body cut off by the frame, or outside the active segments in data/segments.json.

Outputs (data/dataset/<source>_<features>[_<n>s]/):
    all.npz              X (N, SEQ, F), y (N,), video (N,), fold (N,), start (N,) frame @30fps
    X_train.npy ...      the default split (fold 0 is validation)
    labels.json, meta.json

fold k = the k-th video of every class (videos shuffled with SEED), so 5-fold
cross-validation always holds out one whole video per class.
"""

from pathlib import Path
import argparse
import json

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"
OUTPUT_ROOT = ROOT / "data" / "dataset"

TARGET_FPS = 30.0
SEQ_LENGTH = 30
STRIDE = 15
SEED = 42
MIN_DETECTED = 0.8     # keep a window only if >= 80 % of its frames are usable (see valid_mask)
FRAME_JOINTS = [0, 11, 12, 23, 24, 25, 26, 27, 28]   # must be inside the image
IMAGE_MARGIN = 0.02
_seg_file = ROOT / "data" / "segments.json"
SEGMENTS = {k: v for k, v in json.loads(_seg_file.read_text()).items() if not k.startswith("_")}     if _seg_file.exists() else {}

# MediaPipe landmark ids
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 23, 24, 25, 26, 27, 28

ANGLES = [  # (a, b, c): angle at b
    (L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN),      # knees
    (L_SH, L_HIP, L_KN), (R_SH, R_HIP, R_KN),      # hips
    (L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR),        # elbows
    (L_HIP, L_SH, L_EL), (R_HIP, R_SH, R_EL),      # shoulders
]


# ---------------------------------------------------------------- loading
def load_motion(path):
    motion = np.load(path)
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape {motion.shape}: {path}")
    if not np.isfinite(motion).all():
        raise ValueError(f"Motion contains NaN or Inf: {path}")
    return motion.astype(np.float64)


def resample(motion, fps, target_fps=TARGET_FPS):
    """Linear resampling along time to target_fps."""
    if abs(fps - target_fps) < 0.1:
        return motion
    T = len(motion)
    t_src = np.arange(T) / fps
    t_dst = np.arange(0, t_src[-1] + 1e-9, 1.0 / target_fps)
    flat = motion.reshape(T, -1)
    out = np.stack([np.interp(t_dst, t_src, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape(len(t_dst), 33, 3)


# --------------------------------------------------------------- features
def joint_angle(m, a, b, c):
    v1 = m[:, a] - m[:, b]
    v2 = m[:, c] - m[:, b]
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi          # 0..1


def make_features(motion, kind):
    """motion (T, 33, 3) -> (T, F)"""
    if kind == "xyz":
        return motion.reshape(len(motion), -1)
    if kind == "body":
        return make_body_features(motion)

    # pelvis-centred and normalised by the clip's median torso+leg length
    pelvis = (motion[:, L_HIP] + motion[:, R_HIP]) / 2
    centred = motion - pelvis[:, None]
    shoulder = (motion[:, L_SH] + motion[:, R_SH]) / 2
    torso = np.linalg.norm(shoulder - pelvis, axis=-1)
    leg = (np.linalg.norm(motion[:, L_HIP] - motion[:, L_KN], axis=-1)
           + np.linalg.norm(motion[:, L_KN] - motion[:, L_AN], axis=-1))
    scale = np.median(torso + leg) + 1e-8
    centred = centred / scale

    angles = np.stack([joint_angle(motion, *abc) for abc in ANGLES], axis=1)       # 8

    # leg layout: ankle separation (abs, so left/right does not matter) and
    # which way it points; wrist height above shoulders
    d = (motion[:, L_AN] - motion[:, R_AN]) / scale
    horiz = np.linalg.norm(d[:, [0, 2]], axis=-1)
    layout = np.stack([
        horiz,                                   # feet distance on the floor
        np.abs(d[:, 1]),                         # height difference of the feet
        ((motion[:, L_WR, 1] + motion[:, R_WR, 1]) / 2 - shoulder[:, 1]) / scale,
        (pelvis[:, 1] - np.median(pelvis[:, 1])) / scale,   # pelvis up/down
    ], axis=1)

    return np.concatenate([centred.reshape(len(motion), -1), angles, layout], axis=1)


def body_yaw(motion, smooth_s=1.0):
    """Per-frame unit hip-line direction on the floor (x, 0, z), smoothed over
    ~smooth_s seconds so a noisy hip depth does not spin the body frame."""
    h = motion[:, R_HIP] - motion[:, L_HIP]
    h[:, 1] = 0.0
    h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-8
    k = max(1, int(round(smooth_s * TARGET_FPS)))
    kernel = np.ones(k) / k
    pad = np.pad(h, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
    h = np.stack([np.convolve(pad[:, i], kernel, mode="valid") for i in range(3)], axis=1)
    h[:, 1] = 0.0
    return h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-8)


def make_body_features(motion):
    pelvis = (motion[:, L_HIP] + motion[:, R_HIP]) / 2
    shoulder = (motion[:, L_SH] + motion[:, R_SH]) / 2
    torso = np.linalg.norm(shoulder - pelvis, axis=-1)
    leg = (np.linalg.norm(motion[:, L_HIP] - motion[:, L_KN], axis=-1)
           + np.linalg.norm(motion[:, L_KN] - motion[:, L_AN], axis=-1))
    scale = np.median(torso + leg) + 1e-8

    side = body_yaw(motion)                                  # body x axis (hip line)
    up = np.array([0.0, 1.0, 0.0])
    fwd = np.cross(side, up)                                  # body z axis (on the floor)
    R = np.stack([side, np.broadcast_to(up, side.shape), fwd], axis=1)   # (T, 3, 3) rows = axes
    local = np.einsum("tij,tkj->tki", R, motion - pelvis[:, None]) / scale

    angles = np.stack([joint_angle(motion, *abc) for abc in ANGLES], axis=1)       # 8

    feet = local[:, L_AN] - local[:, R_AN]
    knees = local[:, L_KN] - local[:, R_KN]
    extra = np.stack([
        np.abs(feet[:, 0]),                     # feet side-by-side distance  (squat, jumping jack)
        np.abs(feet[:, 2]),                     # feet front-back distance    (lunge)
        np.abs(feet[:, 1]),                     # feet height difference
        np.abs(knees[:, 2]),                    # knees front-back
        np.abs(angles[:, 0] - angles[:, 1]),    # knee angle asymmetry
        np.abs(angles[:, 2] - angles[:, 3]),    # hip angle asymmetry
        (local[:, L_WR, 1] + local[:, R_WR, 1]) / 2 - (local[:, L_SH, 1] + local[:, R_SH, 1]) / 2,
        (pelvis[:, 1] - np.median(pelvis[:, 1])) / scale,
    ], axis=1)
    return np.concatenate([local.reshape(len(motion), -1), angles, extra], axis=1)    # 99 + 8 + 8


def create_sequences(features, detected=None, return_starts=False, seq_len=None):
    """Windows of SEQ_LENGTH frames; with a detected mask, windows whose frames
    are mostly filled-in (person not detected) are dropped."""
    L = seq_len or SEQ_LENGTH
    out, starts = [], []
    for s in range(0, len(features) - L + 1, STRIDE):
        if detected is not None and detected[s:s + L].mean() < MIN_DETECTED:
            continue
        out.append(features[s:s + L])
        starts.append(s)
    return (out, starts) if return_starts else out


def valid_mask(path, n_frames, fps):
    """Per-row 'usable frame' mask for a processed clip. A frame is usable when

    1. the person was detected (*_refined.npy has one row per video frame and
       fills undetected stretches with a held pose; *_raw / *_target only hold
       detected frames),
    2. the body is inside the picture: nose, shoulders, hips, knees and ankles
       all within the image (close-up shots cut off the head or the feet, and
       MediaPipe then invents the missing joints),
    3. it lies in an active segment from data/segments.json, if the clip is
       listed there (instruction / standing parts of a video).
    Frame ids and 2D positions come from data/raw_keypoints/<class>/<video>.npz."""
    stem = path.stem.rsplit("_", 1)[0] if path.stem.endswith(("_raw", "_target", "_refined")) else path.stem
    kdir = TEST_KEYPOINT_DIR if path.parent.parent.name == "test_processed" else KEYPOINT_DIR
    npz = kdir / path.parent.name / f"{stem}.npz"
    if not npz.exists():
        return np.ones(n_frames, bool)
    d = np.load(npz, allow_pickle=True)
    img = d["image"]
    frame_ids = img[::33, 0].astype(int)
    xy = img[:, 2:4].reshape(-1, 33, 2)
    inside = ((xy[:, FRAME_JOINTS] >= -IMAGE_MARGIN) & (xy[:, FRAME_JOINTS] <= 1 + IMAGE_MARGIN)).all(axis=(1, 2))

    total = max(int(d["total_frames"]), frame_ids.max() + 1, n_frames)
    ok = np.zeros(total, bool)
    ok[frame_ids[inside]] = True

    seg = SEGMENTS.get(stem)
    if seg:
        t = np.arange(total) / fps
        active = np.zeros(total, bool)
        for a, b in seg["segments"]:
            active |= (t >= a) & (t <= b)
        ok &= active

    if len(frame_ids) == n_frames:          # detected-only file: row i = frame_ids[i]
        return ok[frame_ids]
    return ok[:n_frames]                    # one row per video frame


def prepare(path, fps, features, return_starts=False, seq_len=None):
    """Shared by p4: file -> (N, SEQ, F) float32, motion@30fps [, window start frames]."""
    path = Path(path)
    motion = load_motion(path)
    mask = valid_mask(path, len(motion), fps).astype(float)
    motion = resample(motion, fps)
    if len(mask) > 1:   # nearest-frame resample of the mask
        idx = np.round(np.arange(len(motion)) * fps / TARGET_FPS).astype(int).clip(0, len(mask) - 1)
        mask = mask[idx]
    seqs, starts = create_sequences(make_features(motion, features), mask > 0.5,
                                    return_starts=True, seq_len=seq_len)
    X = np.asarray(seqs, dtype=np.float32)
    return (X, motion, np.array(starts)) if return_starts else (X, motion)


# ------------------------------------------------------------------ main
def build_dataset(source, features, seconds=1, n_folds=5):
    seq_len = int(round(seconds * TARGET_FPS))
    rng = np.random.default_rng(SEED)
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    X, y, video, fold, start = [], [], [], [], []
    for d in class_dirs:
        paths = sorted(d.glob(f"*_{source}.npy"))
        if len(paths) < n_folds:
            raise ValueError(f"{d.name}: need {n_folds} videos, found {len(paths)}")
        order = rng.permutation(len(paths))
        print(f"\nClass: {d.name}")
        for k, idx in enumerate(order):
            path = paths[idx]
            name = path.stem[: -len(source) - 1]
            info = json.loads((d / f"{name}_info.json").read_text())
            seqs, motion, starts = prepare(path, info["fps"], features, return_starts=True, seq_len=seq_len)
            print(f"  fold {k % n_folds}  {name}: {len(motion)} frames @30fps -> {len(seqs)} windows")
            X.append(seqs)
            y += [labels[d.name]] * len(seqs)
            video += [name] * len(seqs)
            fold += [k % n_folds] * len(seqs)
            start += list(starts)

    X = np.concatenate(X).astype(np.float32)
    y, video, fold = np.array(y, np.int64), np.array(video), np.array(fold, np.int64)

    out = OUTPUT_ROOT / (f"{source}_{features}" + (f"_{seconds:g}s" if seconds != 1 else ""))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "all.npz", X=X, y=y, video=video, fold=fold,
             start=np.array(start, np.int64))   # window start frame @30fps
    val = fold == 0
    np.save(out / "X_train.npy", X[~val]); np.save(out / "y_train.npy", y[~val])
    np.save(out / "X_val.npy", X[val]);    np.save(out / "y_val.npy", y[val])
    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    (out / "meta.json").write_text(json.dumps(
        {"source": source, "features": features, "fps": TARGET_FPS,
         "seq_length": seq_len, "stride": STRIDE, "n_features": int(X.shape[2])}, indent=2))

    print(f"\nSaved {out}")
    print(f"X: {X.shape}  per class: {np.bincount(y).tolist()}  labels: {labels}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="refined", choices=["raw", "target", "refined"])
    ap.add_argument("--features", default="body", choices=["xyz", "eng", "body"])
    ap.add_argument("--seconds", type=float, default=1.0, help="window length")
    args = ap.parse_args()
    build_dataset(args.source, args.features, args.seconds)
