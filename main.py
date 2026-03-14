"""
TSSCI Skeleton Viewer — Entry Point
====================================
Takes a video from input/, extracts skeleton via MediaPipe, builds a
TSSCI image, and shows a side-by-side animation (skeleton + TSSCI row).

Usage:
    python main.py <video_filename> [--save]

    video_filename  — file inside the input/ folder
    --save          — also save the animation to output/
"""

import os
import sys
import cv2
import numpy as np

from src.pose_extractor import extract_skeletons
from src.tssci_builder import build_tssci
from src.visualizer import create_animation

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, 'input')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <video_filename> [--save]")
        print("  Place your video in the input/ folder first.")
        sys.exit(1)

    video_name = sys.argv[1]
    save_anim = '--save' in sys.argv

    video_path = os.path.join(INPUT_DIR, video_name)
    if not os.path.isfile(video_path):
        print(f"Error: '{video_path}' not found. Place video in input/.")
        sys.exit(1)

    stem = os.path.splitext(video_name)[0]

    # Step 1: Extract skeletons
    print(f"Processing: {video_name}")
    print("Extracting skeletons with MediaPipe...")
    frames, landmarks_list = extract_skeletons(video_path)
    detected = sum(1 for l in landmarks_list if l is not None)
    print(f"  {len(frames)} frames, {detected} with detected pose")

    # Step 2: Build TSSCI
    print("Building TSSCI image...")
    tssci, _ = build_tssci(landmarks_list)
    print(f"  TSSCI shape: {tssci.shape[0]}x{tssci.shape[1]}x3")

    # Step 3: Save TSSCI image
    tssci_img = (tssci * 255).astype(np.uint8)
    tssci_path = os.path.join(OUTPUT_DIR, f'{stem}_tssci.png')
    cv2.imwrite(tssci_path, cv2.cvtColor(tssci_img, cv2.COLOR_RGB2BGR))
    print(f"  TSSCI saved to: {tssci_path}")

    # Step 4: Animate
    output_anim = None
    if save_anim:
        output_anim = os.path.join(OUTPUT_DIR, f'{stem}_animation.mp4')

    print("Launching animation...")
    create_animation(frames, landmarks_list, tssci, output_anim)


if __name__ == '__main__':
    main()
