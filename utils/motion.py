"""
3D 모션 데이터 공통 함수: 불러오기 / 후처리 / 품질 지표

좌표계: x = 오른쪽, y = 위(+), z = 깊이, 단위 m
BlazePose world landmark 는 '두 골반의 중점'이 원점인 상대 좌표라서
몸 전체가 이동한 정보(점프, 걸음)가 들어 있지 않다.
"""

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.ndimage import maximum_filter1d

N_JOINTS = 33

# 왼쪽/오른쪽 관절 쌍 (팔, 다리) - 좌우 뒤바뀜 보정에 사용
ARM_PAIRS = [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)]
LEG_PAIRS = [(25, 26), (27, 28), (29, 30), (31, 32)]
FOOT_JOINTS = [29, 30, 31, 32]            # 뒤꿈치, 발끝
BODY_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # 지표 계산용 주요 관절

# 뼈 (부모 -> 자식). 골반에서 바깥쪽으로 가는 순서 = 뼈 길이 보정 순서
BONES = [
    (23, 11), (24, 12),                      # 몸통 (골반 -> 어깨)
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),   # 왼팔
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),   # 오른팔
    (23, 25), (25, 27), (27, 29), (27, 31),             # 왼다리
    (24, 26), (26, 28), (28, 30), (28, 32),             # 오른다리
]
# 지표용 주요 뼈 이름
MAJOR_BONES = {
    "L upper arm": (11, 13), "L forearm": (13, 15), "R upper arm": (12, 14), "R forearm": (14, 16),
    "L thigh": (23, 25), "L shank": (25, 27), "R thigh": (24, 26), "R shank": (26, 28),
}
# 시각화용 연결선
POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32), (27, 31), (28, 32),
]


# --------------------------------------------------------------------------
# 1. 불러오기
# --------------------------------------------------------------------------
def load_raw_keypoints(npz_path):
    """검출된 프레임만 이어 붙인 (T, 33, 3) 시퀀스 (데이터셋 스크립트 p2 와 같은 형식)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    seq = [g.sort_values("landmark")[["x", "y", "z"]].values for _, g in df.groupby("frame")]
    return np.asarray(seq, dtype=np.float64)


def load_full_timeline(npz_path):
    """
    영상의 모든 프레임 기준으로 정렬한 데이터. 검출 실패 프레임은 NaN.
    return dict(world (T,33,3), vis (T,33), uv (T,33,2) [pixel], detected (T,), fps, width, height)
    """
    f = np.load(npz_path, allow_pickle=True)
    data, image = f["data"], f["image"]
    T = int(f["total_frames"])
    W, H = int(f["width"]), int(f["height"])

    world = np.full((T, N_JOINTS, 3), np.nan)
    vis = np.zeros((T, N_JOINTS))
    uv = np.full((T, N_JOINTS, 2), np.nan)
    fr, lm = data[:, 0].astype(int), data[:, 1].astype(int)
    world[fr, lm] = data[:, 2:5]
    vis[fr, lm] = data[:, 5]
    uv[fr, lm, 0] = image[:, 2] * W
    uv[fr, lm, 1] = image[:, 3] * H
    detected = ~np.isnan(world[:, 0, 0])
    return dict(world=world, vis=vis, uv=uv, detected=detected,
                fps=float(f["fps"]), width=W, height=H)


# --------------------------------------------------------------------------
# 2. 기본 높이 보정 (프레임마다 발을 바닥 y=0 에 맞춤)
# --------------------------------------------------------------------------
def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    프레임마다 두 발끝(31, 32) 중 낮은 쪽을 y=0 으로 옮기고, 0 아래 값은 0으로 자른다.
    """
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# --------------------------------------------------------------------------
# 3. 추가 후처리
# --------------------------------------------------------------------------
def interpolate_gaps(seq):
    """NaN(검출 실패/제거된 값)을 시간축 선형 보간으로 채운다. seq: (T, J, D)"""
    out = seq.copy()
    T = out.shape[0]
    t = np.arange(T)
    flat = out.reshape(T, -1)
    for k in range(flat.shape[1]):
        col = flat[:, k]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            continue
        flat[:, k] = np.interp(t, t[ok], col[ok])
    return flat.reshape(out.shape)


def remove_spikes(seq, k=8.0, min_jump=0.05):
    """
    순간적으로 튀는 값(outlier) 제거.
    정상적인 움직임은 빠르더라도 앞뒤 프레임의 중간 근처를 지나가지만,
    한 프레임만 튄 값은 앞뒤 프레임의 중간점에서 크게 벗어난다.
    중간점과의 거리가 (중앙값 + k * MAD) 와 min_jump(m) 보다 모두 크면 NaN 으로 바꾼다 -> 이후 보간.
    return: (cleaned seq with NaN, outlier mask (T,J))
    """
    out = seq.copy()
    filled = interpolate_gaps(out)
    resid = np.zeros(filled.shape[:2])
    resid[1:-1] = np.linalg.norm(filled[1:-1] - (filled[:-2] + filled[2:]) / 2, axis=-1)   # (T, J)
    med = np.median(resid, axis=0)
    mad = np.median(np.abs(resid - med), axis=0) + 1e-9
    thr = np.maximum(med + k * 1.4826 * mad, min_jump)
    mask = (resid > thr[None, :]) & ~np.isnan(out[:, :, 0])
    out[mask] = np.nan
    return out, mask


def fix_left_right_swaps(seq, ratio=0.5):
    """
    왼쪽/오른쪽 팔다리가 순간적으로 뒤바뀌는 오류 보정.
    직전 프레임과 비교해 '바꿨을 때' 움직임이 훨씬 작으면(ratio 배 미만) 그 팔/다리 전체를 맞바꾼다.
    return: (fixed seq, number of swapped (frame, limb) events)
    """
    out = seq.copy()
    swaps = 0
    for pairs in (ARM_PAIRS, LEG_PAIRS):
        L = [a for a, _ in pairs]
        R = [b for _, b in pairs]
        for t in range(1, len(out)):
            prev, cur = out[t - 1], out[t]
            if np.isnan(prev[L]).any() or np.isnan(cur[L]).any():
                continue
            keep = np.linalg.norm(cur[L] - prev[L], axis=1).sum() + np.linalg.norm(cur[R] - prev[R], axis=1).sum()
            swap = np.linalg.norm(cur[R] - prev[L], axis=1).sum() + np.linalg.norm(cur[L] - prev[R], axis=1).sum()
            if swap < ratio * keep:
                out[t, L], out[t, R] = cur[R].copy(), cur[L].copy()
                swaps += 1
    return out, swaps


def lowpass_filter(seq, fps, cutoff=6.0, order=4):
    """
    Butterworth 저역통과 필터를 앞뒤로 적용(filtfilt -> 시간 지연 없음).
    사람 동작은 대부분 6Hz 이하라서, 그보다 빠른 떨림(jitter)만 제거된다.
    """
    b, a = butter(order, cutoff / (fps / 2.0), btype="low")
    flat = seq.reshape(seq.shape[0], -1)
    return filtfilt(b, a, flat, axis=0).reshape(seq.shape)


def enforce_bone_lengths(seq):
    """
    사람 뼈 길이는 변하지 않으므로, 각 뼈를 시퀀스 전체의 중앙값 길이로 맞춘다.
    뼈 방향은 그대로 두고 길이만 바꾸며, 골반에서 바깥쪽 순서로 처리해 자식 관절이 함께 움직이게 한다.
    얼굴 관절(0~10)은 어깨 중심의 이동량만큼 함께 이동시킨다.
    """
    out = seq.copy()
    med = {bone: np.median(np.linalg.norm(seq[:, bone[1]] - seq[:, bone[0]], axis=1)) for bone in BONES}
    for (p, c) in BONES:
        direction = seq[:, c] - seq[:, p]                              # 원래 방향
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-9
        out[:, c] = out[:, p] + direction * med[(p, c)]
    shoulder_shift = (out[:, 11] + out[:, 12]) / 2 - (seq[:, 11] + seq[:, 12]) / 2
    out[:, :11] = seq[:, :11] + shoulder_shift[:, None, :]
    return out


def recover_root_motion(world, uv, fps, cutoff=6.0, dead_zone=0.02, window=0.6):
    """
    BlazePose world 좌표는 골반이 항상 원점이라 점프/좌우 이동이 사라진다.
    2D 영상에서 그 정보를 되찾는다 (카메라 고정 가정).
      - pixel -> m 변환 비율 = 3D 몸 길이(m) / 2D 몸 길이(pixel)  (영상 전체 중앙값)
      - 좌우 이동 : 2D 골반 중심의 x 이동량
      - 공중 높이 : 왼발/오른발 각각이 '자기 바닥선'보다 올라간 양 중 작은 값
                    (두 발이 모두 떠야 점프. 한 발만 들면 0)
                    dead_zone(m) 이하의 작은 값은 노이즈로 보고 0 처리
    return: root_x (T,), air (T,)  [m]
    """
    hip2d = (uv[:, 23] + uv[:, 24]) / 2
    sh2d = (uv[:, 11] + uv[:, 12]) / 2
    ank2d = (uv[:, 27] + uv[:, 28]) / 2
    sh3d = (world[:, 11] + world[:, 12]) / 2
    hip3d = (world[:, 23] + world[:, 24]) / 2
    ank3d = (world[:, 27] + world[:, 28]) / 2
    len3d = np.linalg.norm(sh3d - hip3d, axis=1) + np.linalg.norm(hip3d - ank3d, axis=1)
    len2d = np.linalg.norm(sh2d - hip2d, axis=1) + np.linalg.norm(hip2d - ank2d, axis=1)
    scale = np.nanmedian(len3d / len2d)                                # m per pixel

    root_x = (hip2d[:, 0] - np.nanmedian(hip2d[:, 0])) * scale        # 오른쪽 +
    # 바닥선: 주변 ±window 초 안에서 그 발이 가장 낮았던 위치 (이미지 v 는 아래가 +).
    # 발이 깊이 방향으로 움직이면 화면 속 바닥 높이도 달라지므로 영상 전체가 아닌 '근처 구간' 기준을 쓴다.
    # 점프는 0.5초 이내로 짧아서 주변 구간에 반드시 착지 순간이 포함된다.
    w = int(round(window * fps))
    rises = []
    for joints in ([29, 31], [30, 32]):                                  # 왼발(뒤꿈치, 발끝), 오른발
        v = interpolate_gaps(np.nanmax(uv[:, joints, 1], axis=1)[:, None, None])[:, 0, 0]
        rises.append(maximum_filter1d(v, size=2 * w + 1, mode="nearest") - v)
    air = np.maximum(np.minimum(rises[0], rises[1]) * scale - dead_zone, 0)

    both = interpolate_gaps(np.stack([root_x, air], axis=1)[:, :, None])[:, :, 0]
    if len(both) > 15:
        both = lowpass_filter(both, fps, cutoff)
    return both[:, 0], np.maximum(both[:, 1], 0)


def place_on_ground(seq, root_x, air):
    """
    프레임마다 가장 낮은 발 관절(뒤꿈치+발끝)을 바닥 y=0 에 놓고, 점프 중이면 공중 높이(air)만큼 띄운다.
    관절을 0으로 자르지 않고 몸 전체를 옮기므로 자세가 변형되지 않는다.
    """
    out = seq.copy()
    out[:, :, 0] += root_x[:, None]
    lowest = out[:, FOOT_JOINTS, 1].min(axis=1)
    out[:, :, 1] += (air - lowest)[:, None]
    return out


def refine_motion(timeline, cutoff=6.0):
    """
    전체 개선 파이프라인.
    1) 튀는 값 제거 (+ 몸 전체가 흔들린 '불량 프레임'은 통째로 제거)
    -> 2) 검출 실패/제거 구간 보간 -> 3) 좌우 뒤바뀜 보정
    -> 4) 저역통과 필터(떨림 제거) -> 5) 뼈 길이 고정
    -> 6) 2D 영상에서 좌우 이동/점프 높이 복원 -> 7) 발을 바닥에 붙이기(점프 시에는 띄움)
    """
    fps = timeline["fps"]
    seq, spike_mask = remove_spikes(timeline["world"])

    # 불량 프레임: 관절의 30% 이상이 튀었거나, 검출 실패 프레임과 맞닿은 프레임(±2)
    # (영상 전환 효과 등으로 검출이 흔들리는 구간) -> 3D/2D 모두 버리고 앞뒤에서 보간
    bad = (spike_mask.mean(axis=1) > 0.3) | ~timeline["detected"]
    bad = maximum_filter1d(bad.astype(np.uint8), size=5) > 0
    seq[bad] = np.nan
    uv = timeline["uv"].copy()
    uv[bad] = np.nan

    seq = interpolate_gaps(seq)
    seq, n_swaps = fix_left_right_swaps(seq)
    seq = lowpass_filter(seq, fps, cutoff)
    seq = enforce_bone_lengths(seq)
    root_x, air = recover_root_motion(timeline["world"], uv, fps, cutoff)
    seq = place_on_ground(seq, root_x, air)
    info = dict(spikes=int(spike_mask.sum()), swaps=int(n_swaps),
                missing_frames=int((~timeline["detected"]).sum()),
                bad_frames=int(bad.sum()))
    return seq, info


# --------------------------------------------------------------------------
# 4. 품질 지표
# --------------------------------------------------------------------------
def jitter(seq, fps, frames=None):
    """평균 관절 가속도 크기 (m/s^2). 클수록 덜덜 떨림."""
    frames = np.arange(len(seq)) if frames is None else frames
    f = np.asarray(frames)
    x = seq[:, BODY_JOINTS]
    ok = (f[2:] - f[:-2]) == 2
    acc = (x[2:] - 2 * x[1:-1] + x[:-2])[ok] * fps ** 2
    return float(np.nanmean(np.linalg.norm(acc, axis=-1)))


def bone_length_cv(seq):
    """주요 뼈 길이의 변동계수(표준편차/평균, %) 평균. 0에 가까울수록 뼈 길이가 일정."""
    cvs = []
    for p, c in MAJOR_BONES.values():
        L = np.linalg.norm(seq[:, c] - seq[:, p], axis=1)
        cvs.append(np.nanstd(L) / np.nanmean(L) * 100)
    return float(np.mean(cvs))


def lr_flip_rate(seq):
    """앞뒤 프레임 사이 좌우 뒤바뀜이 의심되는 비율(%) - 다리 기준."""
    _, n = fix_left_right_swaps(seq)
    return n / max(1, len(seq) - 1) * 100


def flight_stats(seq, thr=0.01):
    """바닥(y=0) 기준 데이터에서 두 발이 모두 thr(m) 이상 떠 있는 구간 = 점프. 횟수와 최대 높이(cm)."""
    low = seq[:, FOOT_JOINTS, 1].min(axis=1)
    air = low > thr
    jumps = int(air[0]) + int(np.sum(air[1:] & ~air[:-1]))
    return dict(jumps=jumps, max_air=float(max(low.max(), 0) * 100))
