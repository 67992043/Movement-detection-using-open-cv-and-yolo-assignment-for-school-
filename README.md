# Movement Detection using OpenCV and YOLO

This package contains two standalone Python scripts for detecting movement in webcam feeds or video files:
1. `opencv_motion.py`: Classical computer vision approach using MOG2 Background Subtraction and contour filtering.
2. `yolo_motion.py`: Deep learning approach using Ultralytics YOLO + ByteTrack object tracking and frame-to-frame displacement calculation.

## 1. Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 2. Usage

### Option A: OpenCV Movement Detection (`opencv_motion.py`)
Detects pixel-level motion by comparing incoming frames against a dynamically learned background model.

* **Run with default webcam:**
  ```bash
  python opencv_motion.py
  ```
* **Run on a video file with custom sensitivity:**
  ```bash
  python opencv_motion.py --source sample.mp4 --min-area 1500
  ```
* **Save output video:**
  ```bash
  python opencv_motion.py --source sample.mp4 --output result_opencv.mp4
  ```

### Option B: YOLO Movement Detection (`yolo_motion.py`)
Detects and classifies objects, assigns persistent tracking IDs with ByteTrack, and flags an object as `MOVING` when its center point shifts beyond a pixel threshold.

* **Run with default webcam (auto-downloads `yolo26n.pt` on first run):**
  ```bash
  python yolo_motion.py
  ```
* **Run on a video file with custom displacement threshold:**
  ```bash
  python yolo_motion.py --source sample.mp4 --move-threshold 12.0 --conf 0.45
  ```
* **Use a different YOLO weight file (e.g., `yolo11n.pt`) and save video:**
  ```bash
  python yolo_motion.py --source sample.mp4 --model yolo11n.pt --output result_yolo.mp4
  ```

Press **`q`** at any time while the display window is active to stop execution.
