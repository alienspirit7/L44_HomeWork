# TSSCI Skeleton Viewer

A Python tool that takes a video of a person performing a movement, extracts the body skeleton from every frame using **MediaPipe**, constructs a **TSSCI (Tree Structure Skeleton Color Image)**, and displays a synchronized side-by-side animation where the skeleton movement plays alongside the TSSCI being built row by row.

---

## Table of Contents

- [What is TSSCI and Why Does It Matter?](#what-is-tssci-and-why-does-it-matter)
- [How TSSCI Encodes an Entire Video in One Image](#how-tssci-encodes-an-entire-video-in-one-image)
- [What This Project Does](#what-this-project-does)
- [Example Output](#example-output)
- [Project Structure](#project-structure)
- [Data Flow](#data-flow)
- [Step-by-Step Pipeline Explanation](#step-by-step-pipeline-explanation)
- [Installation](#installation)
- [Usage](#usage)
- [Reference](#reference)
- [Acknowledgements](#acknowledgements)
- [Disclaimer](#disclaimer)
- [License](#license)

---

## What is TSSCI and Why Does It Matter?

Analyzing human movement from video is fundamental to fields like **physiotherapy**, **sports science**, and **rehabilitation**. The traditional approach processes video frame by frame — detecting poses, tracking joints over time, and comparing temporal sequences. This is computationally expensive, requires synchronization between movements, and demands manual labeling of when an exercise starts and ends.

**TSSCI (Tree Structure Skeleton Color Image)** is a technique that eliminates these problems by compressing an entire movement sequence into a **single static image**. The key insight from the research paper by Segal, Hadar & Lhotska (2023) is:

> If we represent the entire movement as one image — a "super object" — then we can use **any standard image-processing neural network** (CNNs, VAEs, Siamese networks, YOLO, U-Net, etc.) to work with human movements, the same way these networks work with photographs of cats, faces, or any other visual object.

This means:
- **Classification**: A CNN can label what exercise is being performed, just like it labels objects in photos.
- **Comparison**: A Siamese twin network can score how similar a patient's movement is to a therapist's reference, just like it compares two face photos.
- **Generation**: A VAE can create new synthetic movements for data augmentation, just like it generates new faces.
- **Detection**: YOLO can locate a specific movement within a long video, just like it detects objects in an image.

No frame-by-frame temporal processing is needed — the temporal information is baked into the spatial structure of the TSSCI image itself.

---

## How TSSCI Encodes an Entire Video in One Image

The conversion from video to TSSCI image involves four stages:

### Stage 1 — Skeleton Extraction

A pose estimation model (MediaPipe in our implementation) processes each video frame and outputs a **skeleton**: a set of key points representing body joints (shoulders, elbows, knees, etc.). Each key point has three values:
- **X** — horizontal position (0.0 = left edge, 1.0 = right edge)
- **Y** — vertical position (0.0 = top, 1.0 = bottom)
- **C** — confidence level (0.0 = uncertain, 1.0 = certain)

MediaPipe detects **33 key points** per skeleton.

### Stage 2 — Tree Reordering via DFS

The 33 key points are not in a meaningful spatial order by default. To ensure that **physically connected joints stay adjacent** in the image, the skeleton is modeled as a tree structure rooted at the hip center, and then traversed using **depth-first search (DFS)**:

```
                          hip_center
                        /     |      \
                  right_leg  left_leg  spine
                   /            \        |
              24→26→28        23→25→27  12→14→16 (right arm)
                /    \          /   \     11→13→15 (left arm)
              30      32     29     31      0 (nose → face)
```

During DFS, when the traversal backtracks from one branch to start another, the **branch-root node is duplicated**. This preserves the spatial continuity — adjacent columns in the TSSCI always represent physically connected body parts. The result is **53 ordered key point slots** per frame (33 unique + 20 backtrack duplicates).

### Stage 3 — Normalization

All X and Y values across **all frames simultaneously** are Min-Max normalized to the [0, 1] range. This ensures:
- The skeleton is centered regardless of where the person stands in the frame
- Different camera distances and resolutions produce comparable TSSCI images
- The resulting pixel values map cleanly to the 0–255 color range

Key points with confidence below 0.3 are excluded from normalization range calculations to prevent noisy outliers from distorting the scale. Frames where no skeleton was detected are filled using **"complement from the left"** — each missing frame inherits the last successfully detected pose.

### Stage 4 — RGB Mapping

The three normalized values per key point map directly to color channels:

| Channel | Encodes | Visual meaning |
|---------|---------|----------------|
| **Red** | X position | Horizontal location of the joint |
| **Green** | Y position | Vertical location of the joint |
| **Blue** | Confidence | How certain the detector is about this joint |

The final TSSCI image has dimensions: **num_frames (rows) x 53 (columns) x 3 (RGB channels)**.

### Reading a TSSCI Image

- **Rows** = time axis. Top row is the first frame, bottom row is the last frame.
- **Columns** = body parts in DFS order. Left columns are legs, middle columns are arms, right columns are head.
- **Vertical color stripes** indicate body parts that stay in the same position across frames (e.g., a standing leg).
- **Color changes along a column** indicate movement of that body part over time.
- **Repeating horizontal patterns** reveal the cyclic nature of exercises (e.g., arm raises repeated 10 times).
- **The size of the "object"** in the image encodes movement speed: a compact object means fast movement, a large object means slow movement.

---

## What This Project Does

This project implements the TSSCI construction pipeline and adds a **visual debugging tool** — a synchronized side-by-side animation that helps you understand what each row of the TSSCI represents:

1. **Reads** a video file from the `input/` folder
2. **Extracts** the body skeleton from every frame using MediaPipe PoseLandmarker
3. **Constructs** the TSSCI image (DFS reordering, normalization, RGB mapping)
4. **Saves** the TSSCI as a PNG image to the `output/` folder
5. **Displays** an interactive animation with two synchronized panels:
   - **Left panel**: the original video frame with the detected skeleton overlaid (green bones, red joints)
   - **Right panel**: the complete TSSCI image with a yellow highlight bar tracking which row corresponds to the current frame

---

## Example Output

### Side-by-Side Animation Screenshot

The animation plays the video frame-by-frame on the left while highlighting the corresponding TSSCI row on the right. This screenshot is taken mid-playback:

![Animation Screenshot](output/animation_screenshot.png)

- **Left**: the original video frame with MediaPipe skeleton drawn on top. Green lines connect adjacent joints; red dots mark each detected key point.
- **Right**: the full TSSCI image. The yellow horizontal bar shows which row corresponds to the current frame. Each vertical stripe is one body key point tracked over time.

### TSSCI Image

The complete TSSCI generated from the example video. The entire movement — every frame, every joint position, every confidence value — is encoded in this single image:

![TSSCI Image](output/example_video_for_skeleton_tssci.png)

---

## Project Structure

```
L44_HomeWork/
│
├── main.py                        Entry point — orchestrates the full pipeline
├── src/                           Core modules (each under 150 lines)
│   ├── __init__.py
│   ├── skeleton_tree.py           DFS tree definition and traversal order
│   ├── pose_extractor.py          MediaPipe PoseLandmarker wrapper
│   ├── tssci_builder.py           TSSCI construction, normalization, gap-filling
│   └── visualizer.py              Side-by-side matplotlib animation
│
├── input/                         Place video files here before processing
│   └── example_video_for_skeleton.mp4
│
├── output/                        Generated results are saved here
│   ├── example_video_for_skeleton_tssci.png
│   ├── example_video_for_skeleton_animation.mp4
│   └── animation_screenshot.png
│
├── pose_landmarker_lite.task      MediaPipe model file (download separately)
├── .gitignore
└── README.md
```

### Module Details

| Module | Lines | Responsibility |
|---|---|---|
| `main.py` | 72 | Parses CLI arguments, reads video from `input/`, runs the three pipeline stages, saves TSSCI to `output/`, launches the animation |
| `src/skeleton_tree.py` | 77 | Defines the body skeleton as a parent-children tree, runs DFS traversal with backtrack duplication, exports the 53-element column order and drawing connections |
| `src/pose_extractor.py` | 72 | Initializes MediaPipe PoseLandmarker in VIDEO mode, iterates through all frames, returns raw BGR frames and per-frame landmark arrays (33 x 3) |
| `src/tssci_builder.py` | 90 | Fills missing frames via "complement from left", reorders 33 landmarks to 53 DFS columns, applies Min-Max normalization on X/Y, clips to [0,1] |
| `src/visualizer.py` | 93 | Creates a matplotlib figure with two axes, draws skeleton overlay on video frames, displays TSSCI with animated yellow highlight bar, optionally saves as MP4 |

---

## Data Flow

```
                    ┌──────────────────────────────┐
                    │     input/my_video.mp4        │
                    │     (raw video file)          │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │      pose_extractor.py        │
                    │                               │
                    │  For each frame:              │
                    │  1. Convert BGR → RGB         │
                    │  2. Run MediaPipe             │
                    │     PoseLandmarker            │
                    │  3. Extract 33 landmarks      │
                    │     (x, y, confidence)        │
                    │                               │
                    │  Output:                      │
                    │  • frames[] — raw BGR images  │
                    │  • landmarks[] — (33,3) or    │
                    │    None per frame             │
                    └──────────────┬───────────────┘
                                   │
                    ┌──────────────▼───────────────┐
                    │       tssci_builder.py        │
                    │                               │
                    │  1. Gap-fill missing frames   │
                    │     ("complement from left")  │
                    │                               │
                    │  2. For each frame, reorder   │
                    │     33 landmarks → 53 cols    │
                    │     using DFS traversal       │
                    │     (skeleton_tree.py)        │
                    │                               │
                    │  3. Min-Max normalize X, Y    │
                    │     across ALL frames at once │
                    │     (ignoring low-confidence  │
                    │      points below 0.3)        │
                    │                               │
                    │  4. Clip values to [0, 1]     │
                    │                               │
                    │  Output:                      │
                    │  • TSSCI array                │
                    │    (num_frames × 53 × 3)      │
                    │    float64, range [0, 1]      │
                    └────────┬──────────┬──────────┘
                             │          │
                  ┌──────────▼──┐  ┌────▼──────────────┐
                  │   main.py   │  │   visualizer.py    │
                  │             │  │                    │
                  │ Save TSSCI  │  │ Matplotlib anim:   │
                  │ as PNG to   │  │ • Left:  skeleton  │
                  │ output/     │  │   on video frame   │
                  │             │  │ • Right: TSSCI     │
                  │ (× 255 →   │  │   with yellow bar  │
                  │  uint8 RGB) │  │   tracking row     │
                  └──────┬──────┘  └────────┬──────────┘
                         │                  │
              ┌──────────▼──────────────────▼──────────┐
              │            output/                      │
              │  • my_video_tssci.png     (TSSCI image) │
              │  • my_video_animation.mp4 (if --save)   │
              └─────────────────────────────────────────┘
```

---

## Step-by-Step Pipeline Explanation

### Step 1: Pose Extraction (`src/pose_extractor.py`)

The module opens the video file with OpenCV and processes each frame through MediaPipe's **PoseLandmarker** model (running in `VIDEO` mode for temporal tracking consistency). For each frame, MediaPipe returns either:
- A set of **33 normalized landmarks** — each with (x, y, visibility) values in the [0, 1] range relative to the frame dimensions
- Or **None**, if no human pose could be detected (e.g., the person is out of frame or occluded)

The function returns two parallel lists: the raw BGR frames (for later visualization) and the landmark arrays.

### Step 2: TSSCI Construction (`src/tssci_builder.py`)

This is the core of the project. It transforms the raw per-frame landmarks into the TSSCI image through three sub-steps:

**2a. Gap-filling** — Frames where MediaPipe failed to detect a pose receive the landmarks from the **most recent successful detection**. This "complement from the left" strategy (described in Section 5.5 of the reference article) prevents black rows in the TSSCI and maintains visual continuity. If the very first frames have no detection, they are filled with zeros.

**2b. DFS reordering** — Each frame's 33 landmarks are rearranged into 53 columns according to the depth-first traversal order defined in `skeleton_tree.py`. A virtual **hip_center** node (the midpoint of left hip #23 and right hip #24) serves as the tree root. The DFS visits: right leg → left leg → right arm → left arm → head. When backtracking from a branch, the branch-root node is written again, ensuring that adjacent columns always represent **physically connected joints**. This adjacency is what makes the TSSCI meaningful as an image — nearby pixels encode nearby body parts.

**2c. Normalization** — The X and Y channels are Min-Max normalized across **all frames simultaneously** (not per-frame). This global normalization, described in Section 5.2 of the article (Equations 3-6), ensures that the person's position relative to the camera does not affect the TSSCI — only the relative joint positions matter. Points with confidence below 0.3 are excluded from the min/max computation to avoid noise distortion.

### Step 3: Visualization (`src/visualizer.py`)

A matplotlib animation displays two synchronized panels:
- **Left**: each video frame with the skeleton drawn on top using OpenCV — green lines for bone connections, red circles for joint key points. Only key points with visibility above 0.3 are drawn.
- **Right**: the complete TSSCI image displayed as a color bitmap. A yellow rectangle highlights the row corresponding to the current frame, scrolling downward as the animation plays. The x-axis shows the DFS-ordered key point columns (0–52), and the y-axis shows the frame number.

The animation runs at ~15 fps for smooth viewing. If the `--save` flag is used, it is also written to an MP4 file via ffmpeg.

---

## Installation

### Prerequisites

- **Python 3.9+**
- **ffmpeg** — only needed if you use `--save` to export the animation as video

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd L44_HomeWork

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Download the MediaPipe Pose Model

The pose detection model file is not included in the repository due to its size (~5.6 MB). Download it to the project root:

```bash
curl -L -o pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

---

## Usage

### 1. Place your video in `input/`

Copy any video file (`.mp4`, `.avi`, `.mov`) containing a person performing a movement into the `input/` folder. An example video is already provided.

### 2. Run the pipeline

```bash
source venv/bin/activate
python main.py example_video_for_skeleton.mp4
```

This will:
1. Extract skeleton landmarks from every frame
2. Build the TSSCI image and save it to `output/example_video_for_skeleton_tssci.png`
3. Open an interactive animation window

### 3. Save the animation as video (optional)

```bash
python main.py example_video_for_skeleton.mp4 --save
```

This additionally exports the animation to `output/example_video_for_skeleton_animation.mp4` (requires ffmpeg).

### 4. Process your own video

```bash
cp ~/Downloads/my_exercise.mp4 input/
python main.py my_exercise.mp4 --save
```

Output files will appear in `output/`:
- `my_exercise_tssci.png` — the TSSCI image
- `my_exercise_animation.mp4` — the side-by-side animation (if `--save` was used)

---

## Reference

This project implements the TSSCI concept described in:

> **Segal, Y.; Hadar, O.; Lhotska, L.** "Using EfficientNet-B7 (CNN), Variational Auto Encoder (VAE) and Siamese Twins' Networks to Evaluate Human Exercises as Super Objects in a TSSCI Images."
> *Journal of Personalized Medicine* **2023**, *13*(5), 874.
>
> DOI: [10.3390/jpm13050874](https://doi.org/10.3390/jpm13050874)

The article introduces the concept of representing human movement as a **static super object** within a TSSCI image. It demonstrates the approach using three neural network architectures:
- **EfficientNet-B7** (CNN) — for classifying six types of physiotherapy exercises
- **Variational Auto Encoder** (VAE) — for generating synthetic movements and merging different exercises
- **Siamese Twin Network** — for scoring how well a patient mimics an expert physiotherapist's movement

The original research uses OpenPose (25 key points, expanded to 49 via DFS). This project adapts the method to MediaPipe (33 key points, expanded to 53 via DFS), which runs on CPU without requiring a GPU.

## Acknowledgements

- **MediaPipe** — Pose estimation is powered by Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe) framework and its [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) model (`pose_landmarker_lite.task`). MediaPipe is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
- **OpenCV** — Video I/O and skeleton drawing use [OpenCV](https://opencv.org/), licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

---

## Disclaimer

This project was created for **study purposes only** as a home assignment for an AI Development Course. It is not intended for production use, commercial applications, or medical decision-making.

## License

The TSSCI method is described in the open-access article cited above, published under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.
