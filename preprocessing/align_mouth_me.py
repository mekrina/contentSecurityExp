import cv2
import numpy as np
from tqdm import tqdm
import os
import os.path as osp
import argparse
import subprocess
from glob import glob
import shutil
import json
import mediapipe as mp
import time

# ===================== 新增：MediaPipe 相关定义（从借鉴代码迁移） =====================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

# MediaPipe 嘴部关键点索引（借鉴代码中的定义）
LIP_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78,
    95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    13, 15, 17, 18, 291
]

TOP_CENTER = [13, 14, 15]
BOTTOM_CENTER = [17, 18, 87]

STD_SIZE = (256, 256)           # 原代码保持的输出尺寸（但逐帧裁剪时不强制resize）
CROP_MARGIN = 10                # 嘴部裁剪时的padding，可调
CROP_TARGET_SIZE = (96, 96)     # 你想最终输出的嘴部ROI大小（可与借鉴代码保持一致）

def extract_mouth_patch(frame, landmarks):
    h, w, _ = frame.shape
    xs = [int(landmarks[i].x * w) for i in LIP_INDICES]
    ys = [int(landmarks[i].y * h) for i in LIP_INDICES]
    
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    # 计算当前嘴部宽度和高度
    mouth_width = max_x - min_x
    mouth_height = max_y - min_y
    
    # 动态 margin：基于嘴宽的倍数（类似源代码的 window_margin 效果）
    extra_margin = int(mouth_width * 0.8)   # 0.6~1.0 可调，越大越宽松
    # 或固定大值：extra_margin = 60
    
    min_x = max(min_x - extra_margin, 0)
    max_x = min(max_x + extra_margin, w)
    min_y = max(min_y - extra_margin//2, 0)   # 上下可以不对称，嘴更靠下
    max_y = min(max_y + extra_margin, h)
    
    crop = frame[min_y:max_y, min_x:max_x]
    if crop.size > 0:
        crop = cv2.resize(crop, CROP_TARGET_SIZE, interpolation=cv2.INTER_AREA)
    else:
        crop = np.zeros((CROP_TARGET_SIZE[1], CROP_TARGET_SIZE[0], 3), dtype=np.uint8)
    
    return crop


def preprocess_video(input_video_path, output_video_path,landmark_path, fps=25):
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"Cannot open video: {input_video_path}")
        return

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Processing {input_video_path} | {frame_count} frames | {fps:.2f} fps")

    temp_dir = output_video_path + ".temp_mouth"
    os.makedirs(temp_dir, exist_ok=True)

    frame_idx = 0
    success_count = 0
    t_start = time.time()

    # 关键修改：每次处理一个视频时才创建 FaceMesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh_local = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh_local.process(rgb)   # 使用局部变量

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            mouth_crop = extract_mouth_patch(frame, landmarks)
            out_path = osp.join(temp_dir, f"mouth_{frame_idx:06d}.png")
            cv2.imwrite(out_path, mouth_crop)
            success_count += 1
        else:
            # 无脸时写黑帧
            black = np.zeros((96, 96, 3), dtype=np.uint8)
            cv2.imwrite(osp.join(temp_dir, f"mouth_{frame_idx:06d}.png"), black)

        frame_idx += 1

    cap.release()
    face_mesh_local.close()    # 主动释放资源，更保险

    print(f"Extracted {success_count}/{frame_idx} mouth patches | {time.time()-t_start:.1f}s")

    if success_count == 0:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return

    # ffmpeg 合成
    ffmpeg_cmd = f"ffmpeg -y -framerate {fps} -i {temp_dir}/mouth_%06d.png " \
                 f"-c:v libx264 -pix_fmt yuv420p  {output_video_path} -loglevel error"

    subprocess.run(ffmpeg_cmd, shell=True, check=True)
    print(f"Successfully wrote mouth video: {output_video_path}")

    shutil.rmtree(temp_dir, ignore_errors=True)


def align_mouth(args):
    video_root = args.video_root
    file_list = args.file_list
    landmark_dir = args.landmark_dir   # 现在可以不使用，但保留参数兼容性
    out_dir = args.out_dir

    with open(file_list, 'r') as f:
        video_list = [line.strip() for line in f if line.strip()]

    for video_item in tqdm(video_list, desc="Processing videos"):
        # 假设 file_list 格式为： relative_path label 或只是 relative_path
        parts = video_item.split()
        rel_path = parts[0]
        video_path = osp.join(video_root, rel_path)

        if not osp.exists(video_path):
            print(f"Video not found: {video_path}")
            continue

        # 输出路径
        mouth_roi_path = video_path.replace(video_root, out_dir)
        os.makedirs(osp.dirname(mouth_roi_path), exist_ok=True)

        wav_path = mouth_roi_path.replace('.mp4', '.wav')

        if osp.exists(wav_path):
            print(f"Already processed (wav exists): {wav_path}")
            continue

        # 获取原始视频帧率
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps <= 0:
            fps = 25.0

        # 核心：替换为 MediaPipe 逐帧嘴部提取 + ffmpeg 合成
        preprocess_video(
            input_video_path=video_path,
            output_video_path=mouth_roi_path,
            landmark_path=None,           # ← 现在不再需要 landmark json
            fps=fps
        )

        if not osp.exists(mouth_roi_path):
            print(f"Failed to create mouth roi video: {mouth_roi_path}")
            continue

        # 提取音频（保持原逻辑）
        cmd = [
            "ffmpeg", "-i", video_path,
            "-f", "wav", "-vn", "-ar", "16000", "-ac", "1",
            "-y", wav_path,
            "-loglevel", "quiet"
        ]
        subprocess.run(cmd, check=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract mouth ROI using MediaPipe')
    parser.add_argument('--video_root', type=str, required=True, help='video root dir')
    parser.add_argument('--file_list', type=str, required=True, help='file list')
    parser.add_argument('--landmark_dir', type=str, required=False, default="", help='landmark dir (unused now)')
    parser.add_argument('--out_dir', type=str, required=True, help='out dir')
    parser.add_argument('--ffmpeg', type=str, default='/usr/bin/ffmpeg', help='ffmpeg path')
    
    args = parser.parse_args()

    # 如果你希望全局只初始化一次 MediaPipe（性能更好）
    # 可以把 mp_face_mesh.FaceMesh(...) 移到这里作为全局变量
    # 但当前代码在函数内初始化/关闭也行（只是稍慢）

    align_mouth(args)

