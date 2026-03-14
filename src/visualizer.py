"""
Side-by-side animation of skeleton movement and TSSCI image.

Left panel:  video frame with skeleton overlay.
Right panel: full TSSCI image with current row highlighted.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle

from src.skeleton_tree import POSE_CONNECTIONS, NUM_COLS

VISIBILITY_THRESHOLD = 0.3


def _draw_skeleton(frame_bgr, landmarks):
    """Draw skeleton connections and key points on a BGR frame."""
    if landmarks is None:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    for a, b in POSE_CONNECTIONS:
        if landmarks[a, 2] > VISIBILITY_THRESHOLD and landmarks[b, 2] > VISIBILITY_THRESHOLD:
            pt1 = (int(landmarks[a, 0] * w), int(landmarks[a, 1] * h))
            pt2 = (int(landmarks[b, 0] * w), int(landmarks[b, 1] * h))
            cv2.line(frame_bgr, pt1, pt2, (0, 255, 0), 2)

    for i in range(landmarks.shape[0]):
        if landmarks[i, 2] > VISIBILITY_THRESHOLD:
            pt = (int(landmarks[i, 0] * w), int(landmarks[i, 1] * h))
            cv2.circle(frame_bgr, pt, 4, (0, 0, 255), -1)

    return frame_bgr


def create_animation(frames, landmarks_list, tssci, output_path=None):
    """
    Create and display (or save) a side-by-side animation.

    Args:
        frames:         list of BGR video frames
        landmarks_list: list of (33,3) arrays or None per frame
        tssci:          float64 TSSCI array (num_frames, NUM_COLS, 3)
        output_path:    if set, save the animation to this file
    """
    tssci_rgb = (tssci * 255).astype(np.uint8)
    num_frames = min(len(frames), tssci.shape[0])

    fig, (ax_skel, ax_tssci) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('TSSCI Skeleton Viewer', fontsize=14, fontweight='bold')

    ax_skel.set_title('Skeleton (MediaPipe)')
    ax_skel.axis('off')

    ax_tssci.set_title('TSSCI Image')
    ax_tssci.set_xlabel('Key Points (DFS order)')
    ax_tssci.set_ylabel('Frame')

    ax_tssci.imshow(tssci_rgb, aspect='auto', interpolation='nearest')
    highlight = Rectangle(
        (-0.5, -0.5), NUM_COLS, 1,
        linewidth=2, edgecolor='yellow', facecolor='none',
    )
    ax_tssci.add_patch(highlight)

    first_rgb = cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB)
    skel_img = ax_skel.imshow(first_rgb)
    frame_text = fig.text(0.5, 0.01, '', ha='center', fontsize=10)

    def update(idx):
        if idx >= num_frames:
            return []
        drawn = _draw_skeleton(frames[idx].copy(), landmarks_list[idx])
        skel_img.set_data(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB))
        highlight.set_y(idx - 0.5)
        frame_text.set_text(f'Frame {idx + 1} / {num_frames}')
        return [skel_img, highlight, frame_text]

    ani = animation.FuncAnimation(
        fig, update, frames=num_frames,
        interval=66, blit=False, repeat=True,
    )

    if output_path:
        print(f"Saving animation to {output_path} ...")
        ani.save(output_path, writer='ffmpeg', fps=15, dpi=100)
        print("Saved.")

    plt.tight_layout()
    plt.show()
