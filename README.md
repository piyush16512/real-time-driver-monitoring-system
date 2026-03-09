Driver Monitoring System
========================

Overview
--------
This project integrates three real-time detectors on a webcam feed:
- Drowsiness detection (MediaPipe Face Landmarker + EAR)
- Phone detection (Ultralytics YOLOv8)
- Smoking/hand-to-mouth detection (MediaPipe Hand + Face landmarks heuristic)

All detections trigger a non-blocking alarm with cooldowns.

Quick start
-----------
1. Create and activate a Python virtual environment (Windows example):

```powershell
python -m venv d:\Project\venv
D:\Project\venv\Scripts\Activate.ps1
```

2. Install requirements:

```powershell
pip install -r requirements.txt
```

Note: On Windows installing `dlib` can require Visual C++ build tools. If installation fails, you may skip dlib — the system will still run using MediaPipe + YOLO.

3. Download mediapipe task models:

```powershell
python model_downloader.py
```

4. Run the monitor:

```powershell
D:\Project\venv\Scripts\python.exe monitor.py
```

Architecture and files
----------------------
- `monitor.py`: Unified application: reads webcam, runs detectors, shows UI, triggers alarms.
- `yolo_detector.py`: Simple YOLOv8 wrapper to detect phones.
- `alarm.py`: Non-blocking alarm manager with cooldowns.
- `model_downloader.py`: Downloads `face_landmarker.task` and `hand_landmarker.task` used by MediaPipe Tasks.
- `drowsiness_alarm.py`: legacy drowsiness script (kept for reference).
- `requirements.txt`: Python dependencies.

Model selection advice
----------------------
- Phone detection: use `yolov8n.pt` (fast) or `yolov8m.pt` for higher accuracy. Pretrained COCO includes "cell phone" class so no extra training needed.
- Smoking detection: COCO doesn't include "cigarette"; we use hand-to-mouth heuristic via MediaPipe. For higher accuracy, collect a small dataset and fine-tune a YOLO model for `cigarette` and/or `smoke`.

Dataset suggestions
-------------------
- Phone: COCO pretrained is sufficient. If you need better in-cabin performance, gather images of drivers holding phones inside cars and fine-tune.
- Smoking: collect driver-focused images/videos containing cigarette usage and annotate bounding boxes or keypoint actions. Public datasets are limited; you may record a small dataset yourself.

Performance tips
----------------
- Use `yolov8n.pt` for real-time on CPU. If you have a GPU, configure Ultralytics to use it.
- Reduce input resolution (e.g., 640) for faster inference.
- Use cooldowns to avoid repeated alarms.

If you want, I can now:
- Install `ultralytics` and test `monitor.py` here (needs internet and packages), or
- Run the monitor with your webcam (requires permissions), or
- Help fine-tune thresholds and visuals.

Which next step would you like?