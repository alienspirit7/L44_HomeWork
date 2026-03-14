"""
Extract pose landmarks from video frames using MediaPipe PoseLandmarker.
"""

import os
import sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'pose_landmarker_lite.task',
)


def extract_skeletons(video_path):
    """
    Extract MediaPipe pose landmarks from each frame of the video.

    Returns:
        frames:         list of BGR images (numpy arrays)
        landmarks_list: list of (33, 3) arrays [x, y, visibility] or None
    """
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Cannot open video '{video_path}'")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    landmarks_list = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(frame_idx * 1000.0 / fps)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            lm = results.pose_landmarks[0]
            arr = np.array([[l.x, l.y, l.visibility] for l in lm])
            landmarks_list.append(arr)
        else:
            landmarks_list.append(None)

        frame_idx += 1

    cap.release()
    landmarker.close()
    return frames, landmarks_list
