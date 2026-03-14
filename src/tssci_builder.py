"""
Build a TSSCI (Tree Structure Skeleton Color Image) from pose landmarks.

Each row  = one frame's key points reordered by DFS traversal.
Channels: R = normalized X, G = normalized Y, B = confidence.
Normalization uses Min-Max across all frames (article Eq. 3-6).
Missing key points are handled via "complementing from the left".
"""

import sys
import numpy as np
from src.skeleton_tree import DFS_ORDER, NUM_COLS

CONFIDENCE_THRESHOLD = 0.3


def _fill_missing(landmarks_list):
    """Replace None frames with the last valid frame (complement from left)."""
    processed = []
    last_valid = None
    for lm in landmarks_list:
        if lm is not None:
            last_valid = lm.copy()
            processed.append(lm)
        elif last_valid is not None:
            processed.append(last_valid.copy())
        else:
            processed.append(np.zeros((33, 3)))
    return processed


def _sample_frames(processed, target):
    """Subsample to target number of frames if needed."""
    if target and len(processed) > target:
        idx = np.linspace(0, len(processed) - 1, target, dtype=int)
        return [processed[i] for i in idx]
    return processed


def _reorder_to_dfs(lm):
    """Map a single frame's 33 landmarks to DFS-ordered row."""
    row = np.zeros((NUM_COLS, 3), dtype=np.float64)
    for col, node in enumerate(DFS_ORDER):
        if node == 'hip_center':
            row[col] = [
                (lm[23, 0] + lm[24, 0]) / 2.0,
                (lm[23, 1] + lm[24, 1]) / 2.0,
                (lm[23, 2] + lm[24, 2]) / 2.0,
            ]
        else:
            row[col] = lm[node]
    return row


def _normalize(tssci):
    """Min-Max normalize X and Y across all frames."""
    mask = tssci[:, :, 2] >= CONFIDENCE_THRESHOLD
    for ch in [0, 1]:  # X, Y channels
        vals = tssci[:, :, ch]
        if mask.any():
            lo, hi = vals[mask].min(), vals[mask].max()
        else:
            lo, hi = vals.min(), vals.max()
        rng = hi - lo if hi > lo else 1.0
        tssci[:, :, ch] = (tssci[:, :, ch] - lo) / rng
    return np.clip(tssci, 0.0, 1.0)


def build_tssci(landmarks_list, num_frames_target=None):
    """
    Build TSSCI from a list of per-frame landmarks.

    Returns:
        tssci:     float64 array (num_frames, NUM_COLS, 3) in [0, 1]
        processed: list of landmark arrays after gap-filling
    """
    processed = _fill_missing(landmarks_list)
    if not processed:
        print("Error: No landmarks detected in video.")
        sys.exit(1)

    processed = _sample_frames(processed, num_frames_target)
    num_frames = len(processed)

    tssci = np.zeros((num_frames, NUM_COLS, 3), dtype=np.float64)
    for i, lm in enumerate(processed):
        tssci[i] = _reorder_to_dfs(lm)

    tssci = _normalize(tssci)
    return tssci, processed
