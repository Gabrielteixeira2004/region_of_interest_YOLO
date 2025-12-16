# Region of Interest YOLO Counter

This project demonstrates how to count objects (specifically motorcycles) passing through a specific "Region of Interest" (ROI) in a video using **YOLOv8** for detection and **Supervision** for tracking and counting.

## Concepts Covered
- **Object Detection**: Identifying motorcycles in a video stream.
- **Object Tracking**: Assigning unique IDs to objects to track them across frames (using ByteTrack).
- **ROI Cropping**: Processing only a specific strip of the video to optimize focus.
- **Coordinate Mapping**: Translating detection coordinates from a cropped image back to the full original frame.
- **Polygon Zones**: Defining a counting area.

## Prerequisites

- [uv](https://github.com/astral-sh/uv) (for fast Python dependency management)
- Python 3.12+

## Setup

1. **Install uv** (if you haven't already):
   ```bash
   # On Windows (PowerShell)
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. **Sync Dependencies**:
   This project uses `pyproject.toml` to define dependencies. You can install them and create a virtual environment automatically with `uv sync`.
   ```bash
   uv sync
   ```
   
   Alternatively, you can just run the script directly with `uv run`, which will set up the environment on the fly.

## Usage

To run the counting script:

```bash
uv run count_roi.py
```

### Configuration
You can modify the `count_roi.py` file to change:
- `VIDEO_SOURCE`: Path to your input video (default: `traffic_jam.mp4`).
- `TARGET_CLASS_IDS`: Which objects to detect (default: `[3]` for motorcycles).
- `yolov8l.pt`: The model size. You can swap to `yolov8n.pt` for speed or `yolov8x.pt` for maximum accuracy.

## Dependencies

- **ultralytics**: The YOLOv8 model framework.
- **supervision**: Utilities for computer vision (annotators, zones, trackers).
- **opencv-python**: For video frame handling and drawing.
