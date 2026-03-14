"""
Skeleton tree definition and DFS traversal order for TSSCI.

Adapts the OpenPose tree structure from the article to MediaPipe's
33-landmark model. The tree is rooted at a virtual "hip_center" node
(midpoint of landmarks 23 and 24) and traversed depth-first, with
branch-root nodes duplicated on backtrack to preserve spatial adjacency.
"""

# Skeleton tree: parent -> [children] for body landmarks
BODY_TREE = {
    24: [26], 26: [28], 28: [30, 32], 30: [], 32: [],
    23: [25], 25: [27], 27: [29, 31], 29: [], 31: [],
    12: [14], 14: [16], 16: [18, 20, 22], 18: [], 20: [], 22: [],
    11: [13], 13: [15], 15: [17, 19, 21], 17: [], 19: [], 21: [],
}

# Head landmarks branching from nose (0)
HEAD_TREE = {
    0: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    1: [], 2: [], 3: [], 4: [], 5: [],
    6: [], 7: [], 8: [], 9: [], 10: [],
}

# MediaPipe Pose connections for drawing skeleton on frames
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (27, 29), (27, 31), (24, 26), (26, 28), (28, 30), (28, 32),
    (0, 1), (0, 4), (1, 2), (2, 3), (3, 7), (4, 5), (5, 6), (6, 8),
    (9, 10),
]


def _dfs(node, tree, order):
    """Recursive DFS with backtrack duplication."""
    order.append(node)
    children = tree.get(node, [])
    for i, child in enumerate(children):
        _dfs(child, tree, order)
        if i < len(children) - 1:
            order.append(node)


def build_dfs_order():
    """
    Build the full DFS traversal order for the skeleton tree.
    Returns list of landmark indices (int) and 'hip_center' (str)
    markers for the virtual root node.
    """
    order = ['hip_center']

    # Right leg
    _dfs(24, BODY_TREE, order)
    order.append('hip_center')

    # Left leg
    _dfs(23, BODY_TREE, order)
    order.append('hip_center')

    # Right arm (via right shoulder 12)
    _dfs(12, BODY_TREE, order)
    order.append('hip_center')

    # Left arm (via left shoulder 11)
    _dfs(11, BODY_TREE, order)

    # Head (nose -> face landmarks)
    order.append(0)
    _dfs(0, HEAD_TREE, order)

    return order


DFS_ORDER = build_dfs_order()
NUM_COLS = len(DFS_ORDER)
