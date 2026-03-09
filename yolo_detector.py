try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

import cv2
import numpy as np

class YOLODetector:
    """Simple wrapper for Ultralytics YOLOv8 small/medium models.

    By default uses `yolov8n.pt` (fast). Exposes `detect(frame)` returning list of detections:
       [{'name': name, 'conf': conf, 'box': (x1,y1,x2,y2)}]
    """
    def __init__(self, model='yolov8n.pt', device='cpu'):
        if YOLO is None:
            raise RuntimeError('Ultralytics YOLO not installed. pip install ultralytics')
        self.model = YOLO(model)
        self.model.fuse()
        self.names = self.model.names

    def detect(self, frame, conf=0.3):
        # frame: BGR image
        results = self.model(frame, imgsz=640, stream=False)
        out = []
        # results can be a Results object
        for r in results:
            boxes = r.boxes
            for b in boxes:
                conf_score = float(b.conf[0]) if hasattr(b, 'conf') else float(b.conf)
                if conf_score < conf:
                    continue
                xyxy = b.xyxy[0].cpu().numpy() if hasattr(b.xyxy, 'cpu') else np.array(b.xyxy[0])
                cls = int(b.cls[0]) if hasattr(b, 'cls') else int(b.cls)
                name = self.names[cls] if cls in self.names else str(cls)
                out.append({'name': name, 'conf': conf_score, 'box': tuple(xyxy)})
        return out
