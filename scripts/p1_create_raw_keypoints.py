"""
Step 1. 영상 -> 3D 관절 데이터 추출 (MediaPipe BlazePose)

- YouTube 영상을 동작(class)별 폴더에 내려받고
- 프레임마다 33개 관절의 3D world 좌표(x, y, z, visibility)를 추출해
  data/raw_keypoints/<class>/<name>.npz 로 저장한다.

저장 형식 (.npz)
  data       : (N, 6)  [frame, landmark, x, y, z, visibility]   <- 사람이 검출된 프레임만
  image      : (N, 6)  [frame, landmark, u, v, z, visibility]   <- 같은 프레임의 2D 이미지 좌표(0~1)
  fps, width, height, total_frames : 영상 정보
  - 'image'(2D 좌표)는 후처리 단계에서 몸 전체의 이동(root motion)을 복원하는 데 사용한다.
  - 검출 실패 프레임은 저장되지 않으므로 frame 번호가 비어 있는 구간 = 검출 실패 구간이다.

실행:  python scripts/p1_create_raw_keypoints.py            (학습 영상 15개)
       python scripts/p1_create_raw_keypoints.py --test     (테스트 영상: data/test_videos -> data/test_keypoints)
테스트 영상은 학습 영상과 다른 채널에서 고르고, 최종 평가와 데모에만 쓴다.
"""

import os
import sys
import argparse
import subprocess

import cv2
import numpy as np
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
TEST_KEYPOINT_DIR = os.path.join(ROOT, "data", "test_keypoints")

# 동작(class) -> 영상 목록 (name, url)
VIDEOS = {
    "squat": [
        ("squat_01", "https://youtube.com/shorts/AKeLM6hikvc"),
        ("squat_02", "https://youtube.com/shorts/uBuYwpxkDt8"),
        ("squat_03", "https://youtube.com/shorts/Xe0R8Subqjc"),
        ("squat_04", "https://www.youtube.com/watch?v=xqvCmoLULNY"),
        ("squat_05", "https://www.youtube.com/watch?v=m0GcZ24pK6k"),
    ],
    "jumping_jack": [
        ("jumping_jack_01", "https://youtube.com/shorts/dXcktD31PeQ"),
        ("jumping_jack_02", "https://youtube.com/shorts/7Pxr4xOrhNk"),
        ("jumping_jack_03", "https://youtube.com/shorts/w2NlCDtfbzE"),
        ("jumping_jack_04", "https://www.youtube.com/watch?v=Q4QnlZs9PqI"),
        ("jumping_jack_05", "https://www.youtube.com/watch?v=c4DAnQ6DtF8"),
    ],
    "lunge": [
        ("lunge_01", "https://youtube.com/shorts/WZ7Vm7zeQh8"),
        ("lunge_02", "https://youtube.com/shorts/piq_47CLDtg"),
        ("lunge_03", "https://youtube.com/shorts/b_2qgdXT_QQ"),
        ("lunge_04", "https://www.youtube.com/watch?v=vGwJJzvSJ5k"),
        ("lunge_05", "https://www.youtube.com/watch?v=d9WKW5Ahy5I"),
    ],
}

# 테스트 영상 (학습 15개와 겹치지 않는 채널, 2026-12-09 선정)
TEST_VIDEOS = {
    "squat": [
        ("squat_t01", "https://www.youtube.com/shorts/J0svvW5LDVY"),         # FightCamp
        ("squat_t02", "https://www.youtube.com/shorts/dhhN_6B5nxE"),         # SaturnoMovement (rejected, see data/segments.json)
        ("squat_t03", "https://www.youtube.com/shorts/Qgpxx1Bxmgs"),         # KevTheTrainer (replaces t02)
    ],
    "jumping_jack": [
        ("jumping_jack_t01", "https://www.youtube.com/watch?v=BNbF52zYRIM"), # Death Fitness
        ("jumping_jack_t02", "https://www.youtube.com/watch?v=Nm3cNG94bEs"), # Horton Barbell
    ],
    "lunge": [
        ("lunge_t01", "https://www.youtube.com/watch?v=lZ7sW0sW9K8"),        # StrengthLog
        ("lunge_t02", "https://www.youtube.com/watch?v=h-DWTFEPsg0"),        # Lotus Training (rejected)
        ("lunge_t03", "https://www.youtube.com/watch?v=B7VQJiVv3xw"),        # Live Lean TV (replaces t02)
    ],
}

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye",
    "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]


def download_video(url, out_path):
    """yt-dlp로 mp4 다운로드 (이미 있으면 건너뜀)."""
    if os.path.exists(out_path):
        print(f"[skip] already downloaded: {out_path}")
        return out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bv*[ext=mp4][height<=1080]+ba[ext=m4a]/b[ext=mp4]/b",
        "--merge-output-format", "mp4",
        "-o", out_path, url,
    ]
    subprocess.run(cmd, check=True)
    print(f"[download] {url} -> {out_path}")
    return out_path


def extract_3d_keypoints(video_path, out_path):
    """영상의 모든 프레임에서 BlazePose 3D world landmark + 2D image landmark 추출."""
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,          # 가장 정확한 모델
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    world_rows, image_rows = [], []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if res.pose_world_landmarks and res.pose_landmarks:
            for i, (w, im) in enumerate(zip(res.pose_world_landmarks.landmark,
                                            res.pose_landmarks.landmark)):
                # y를 뒤집어 위쪽이 +y 가 되도록 (Unity와 같은 좌표계)
                world_rows.append([frame_idx, i, w.x, -w.y, w.z, w.visibility])
                image_rows.append([frame_idx, i, im.x, im.y, im.z, im.visibility])
        frame_idx += 1

    cap.release()
    pose.close()

    world = np.asarray(world_rows, dtype=np.float64)
    image = np.asarray(image_rows, dtype=np.float64)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, data=world, image=image, fps=fps, width=width, height=height,
             total_frames=frame_idx)

    detected = len(np.unique(world[:, 0])) if len(world) else 0
    print(f"[extract] {os.path.basename(video_path)}: {detected}/{frame_idx} frames detected "
          f"({fps:.1f} fps, {width}x{height}) -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="테스트 영상 처리")
    ap.add_argument("--only", nargs="+", help="이 이름의 영상만 처리 (예: squat_t03)")
    args = ap.parse_args()
    videos, vdir, kdir = ((TEST_VIDEOS, TEST_VIDEO_DIR, TEST_KEYPOINT_DIR) if args.test
                          else (VIDEOS, RAW_VIDEO_DIR, RAW_KEYPOINT_DIR))
    for label, items in videos.items():
        for name, url in items:
            if args.only and name not in args.only:
                continue
            video_path = os.path.join(vdir, label, f"{name}.mp4")
            npz_path = os.path.join(kdir, label, f"{name}.npz")
            download_video(url, video_path)
            extract_3d_keypoints(video_path, npz_path)


if __name__ == "__main__":
    main()
