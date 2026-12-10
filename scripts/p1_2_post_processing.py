"""
Step 2. 3D 모션 데이터 후처리

입력 : data/raw_keypoints/<class>/<name>.npz
출력 : data/processed/<class>/
  <name>_raw.npy        (T,33,3)  추출 원본 (검출된 프레임만)
  <name>_target.npy/csv (T,33,3)  높이 보정 (프레임마다 발끝을 바닥 y=0 에 맞춤)
  <name>_refined.npy/csv(T,33,3)  추가 후처리 전체 적용 (영상의 모든 프레임)
                                  튀는 값 제거 -> 보간 -> 좌우 뒤바뀜 보정 -> 떨림 필터
                                  -> 뼈 길이 고정 -> 몸 전체 이동 복원 -> 바닥 정렬
  .csv 는 Unity 에서 바로 읽을 수 있는 형식

실행:  python scripts/p1_2_post_processing.py          (--view 를 붙이면 브라우저 3D 뷰어로 재생)
       python scripts/p1_2_post_processing.py --test   (data/test_keypoints -> data/test_processed)
"""

import os
import sys
import json
import argparse
from glob import glob

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.motion import (load_raw_keypoints, load_full_timeline,
                          create_height_corrected_target, refine_motion)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")


def export_unity_csv(motion, output_path):
    """motion (T,33,3) -> Unity용 CSV [frame, landmark, x, y, z, visibility]"""
    T, J, _ = motion.shape
    frame = np.repeat(np.arange(T), J)
    landmark = np.tile(np.arange(J), T)
    xyz = motion.reshape(-1, 3)
    df = pd.DataFrame({"frame": frame, "landmark": landmark,
                       "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "visibility": 1.0})
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"  Unity CSV -> {output_path} ({T} frames)")


def process_file(npz_path, out_root=OUT_DIR):
    label = os.path.basename(os.path.dirname(npz_path))
    base = os.path.splitext(os.path.basename(npz_path))[0]
    out_dir = os.path.join(out_root, label)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[{label}] {base}")

    # 1) 원본 (검출된 프레임만)
    raw_seq = load_raw_keypoints(npz_path)
    np.save(os.path.join(out_dir, f"{base}_raw.npy"), raw_seq)

    # 2) 높이 보정
    target_seq = create_height_corrected_target(raw_seq)
    np.save(os.path.join(out_dir, f"{base}_target.npy"), target_seq)
    export_unity_csv(target_seq, os.path.join(out_dir, f"{base}_target.csv"))

    # 3) 추가 후처리 전체
    timeline = load_full_timeline(npz_path)
    refined_seq, info = refine_motion(timeline)
    np.save(os.path.join(out_dir, f"{base}_refined.npy"), refined_seq)
    export_unity_csv(refined_seq, os.path.join(out_dir, f"{base}_refined.csv"))

    info.update(total_frames=len(refined_seq), detected_frames=len(raw_seq), fps=timeline["fps"])
    with open(os.path.join(out_dir, f"{base}_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"  frames {len(raw_seq)}/{len(refined_seq)} detected | bad frames re-filled {info['bad_frames']} | spikes removed {info['spikes']} "
          f"| L/R swaps fixed {info['swaps']}")
    return target_seq, refined_seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true", help="마지막 파일을 브라우저 3D 뷰어로 재생")
    parser.add_argument("--test", action="store_true", help="테스트 영상 키포인트 처리")
    args = parser.parse_args()
    src = os.path.join(ROOT, "data", "test_keypoints") if args.test else RAW_KEYPOINTS_DIR
    out_root = os.path.join(ROOT, "data", "test_processed") if args.test else OUT_DIR

    paths = sorted(glob(os.path.join(src, "**", "*.npz"), recursive=True))
    print(f"Found {len(paths)} raw keypoint files")
    target_seq = refined_seq = None
    for path in paths:
        target_seq, refined_seq = process_file(path, out_root)
    print("\nDone processing all keypoint files.")

    if args.view and refined_seq is not None:
        from utils.viser_test import PoseViser
        n = min(len(target_seq), len(refined_seq))
        PoseViser(fps=30).play_two_sequences(target_seq[:n], refined_seq[:n])


if __name__ == "__main__":
    main()
