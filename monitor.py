import cv2
import time
import numpy as np
import os
import mediapipe as mp
import argparse
import json

from alarm import AlarmManager
from yolo_detector import YOLODetector

# Use mediapipe tasks for face and hand landmarker
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Config
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 18
PHONE_CONF = 0.4
PHONE_COOLDOWN = 5
SMOKE_COOLDOWN = 5

# Eye indices for MediaPipe Face Landmarker
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]


def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))


def eye_aspect_ratio(eye_landmarks):
    A = euclidean(eye_landmarks[1], eye_landmarks[5])
    B = euclidean(eye_landmarks[2], eye_landmarks[4])
    C = euclidean(eye_landmarks[0], eye_landmarks[3])
    if C == 0:
        return 0
    return (A + B) / (2.0 * C)


class Monitor:
    def __init__(self, camera_index=0, yolo_model='yolov8n.pt',
                 ear_threshold=None, ear_consec=None, phone_conf=None, cooldown=None, imgsz=640):
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError('Camera failed')

        # runtime config (use passed values or fall back to module defaults)
        self.ear_threshold = EAR_THRESHOLD if ear_threshold is None else ear_threshold
        self.ear_consec = EAR_CONSEC_FRAMES if ear_consec is None else ear_consec
        self.phone_conf = PHONE_CONF if phone_conf is None else phone_conf
        self.cooldown = PHONE_COOLDOWN if cooldown is None else cooldown
        self.imgsz = imgsz

        # initialize alarms
        self.alarm = AlarmManager(cooldown_seconds=self.cooldown)

        # initialize yolo detector
        try:
            self.yolo = YOLODetector(yolo_model)
        except Exception as e:
            print('YOLO init error:', e)
            self.yolo = None

        # initialize mediapipe landmarkers (face + hand)
        script_dir = os.path.dirname(__file__)
        face_model = os.path.join(script_dir, 'face_landmarker.task')
        hand_model = os.path.join(script_dir, 'hand_landmarker.task')

        BaseOptions = python.BaseOptions
        FaceLandmarkerOptions = vision.FaceLandmarkerOptions
        HandLandmarkerOptions = vision.HandLandmarkerOptions
        RunningMode = vision.RunningMode

        if not os.path.exists(face_model) or not os.path.exists(hand_model):
            raise RuntimeError('Required mediapipe .task models missing. Run model_downloader.py')

        # Use IMAGE mode and create detectors once for synchronous calls
        self.face_options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=face_model),
            running_mode=RunningMode.IMAGE,
        )
        self.hand_options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=hand_model),
            running_mode=RunningMode.IMAGE,
        )

        # Create detectors now
        self.face_detector = vision.FaceLandmarker.create_from_options(self.face_options)
        self.hand_detector = vision.HandLandmarker.create_from_options(self.hand_options)

        # state
        self.ear_counter = 0

    def _process_frame(self, frame):
        # returns a dict with detection flags
        flags = {'drowsy': False, 'phone': False, 'smoking': False}

        h, w = frame.shape[:2]

        # 1) YOLO phone detect
        if self.yolo:
            dets = self.yolo.detect(frame, conf=self.phone_conf)
            for d in dets:
                name = d['name'].lower()
                if 'cell phone' in name or 'cellphone' in name or 'phone' in name:
                    flags['phone'] = True
                    # draw box
                    x1, y1, x2, y2 = map(int, d['box'])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(frame, f'PHONE {d["conf"]:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

        # 2) Mediapipe face landmarks for drowsiness
        # create detectors lazily
        if self.face_detector is None:
            self.face_detector = vision.FaceLandmarker.create_from_options(self.face_options)
        if self.hand_detector is None:
            self.hand_detector = vision.HandLandmarker.create_from_options(self.hand_options)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face_res = self.face_detector.detect(mp_image)
        hand_res = self.hand_detector.detect(mp_image)

        if face_res.face_landmarks:
            landmarks = face_res.face_landmarks[0]
            left = [(landmarks[i].x * w, landmarks[i].y * h) for i in LEFT_EYE]
            right = [(landmarks[i].x * w, landmarks[i].y * h) for i in RIGHT_EYE]
            ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0
            cv2.putText(frame, f'EAR: {ear:.3f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            if ear < self.ear_threshold:
                self.ear_counter += 1
            else:
                self.ear_counter = 0
            if self.ear_counter >= self.ear_consec:
                flags['drowsy'] = True

        # 3) Smoking detection heuristic: hand near mouth
        smoking_detected = False
        if hand_res.hand_landmarks and face_res.face_landmarks:
            # use first detected hand & face
            hand = hand_res.hand_landmarks[0]
            landmarks = face_res.face_landmarks[0]
            # approximate mouth center using landmark ~0.. use 13..14? We'll use 13 (upper lip) and 14 (lower lip)
            mouth_pts = [(landmarks[13].x * w, landmarks[13].y * h), (landmarks[14].x * w, landmarks[14].y * h)]
            mouth_center = ( (mouth_pts[0][0]+mouth_pts[1][0])/2.0, (mouth_pts[0][1]+mouth_pts[1][1])/2.0 )
            # hand tip index finger landmark 8
            hx = hand[8].x * w
            hy = hand[8].y * h
            d = np.linalg.norm(np.array([hx,hy]) - np.array(mouth_center))
            # heuristic threshold proportional to face size (use distance between eyes as scale)
            eye_left = np.array([landmarks[33].x*w, landmarks[33].y*h])
            eye_right = np.array([landmarks[263].x*w, landmarks[263].y*h])
            eye_dist = np.linalg.norm(eye_left - eye_right)
            if d < eye_dist * 0.6:
                smoking_detected = True
                flags['smoking'] = True
                cv2.circle(frame, (int(hx), int(hy)), 6, (0,255,255), -1)

        # overlay flags
        if flags['drowsy']:
            cv2.putText(frame, 'DROWSINESS ALERT', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
        if flags['phone']:
            cv2.putText(frame, 'PHONE DETECTED', (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,0,0), 3)
        if flags['smoking']:
            cv2.putText(frame, 'SMOKING/HAND-TO-MOUTH', (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        return frame, flags

    def run(self):
        print('Starting monitor. Press q to quit.')
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            display_frame, flags = self._process_frame(frame)

            # trigger alarms with cooldowns
            if flags['drowsy']:
                self.alarm.trigger('drowsy')
            if flags['phone']:
                self.alarm.trigger('phone')
            if flags['smoking']:
                self.alarm.trigger('smoking')

            # overlay current tunables
            cv2.putText(display_frame, f'EAR_thr={self.ear_threshold:.3f} EAR_fr={self.ear_consec}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
            cv2.putText(display_frame, f'Phone_conf={self.phone_conf:.2f} Cooldown={self.cooldown}s', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
            cv2.putText(display_frame, "Keys: [/] EAR, +/- PhoneConf, c/x Cooldown, s Save, r Reset, q Quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)
            cv2.imshow('Driver Monitor', display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('['):
                self.ear_threshold = max(0.05, self.ear_threshold - 0.01)
            elif key == ord(']'):
                self.ear_threshold = min(0.5, self.ear_threshold + 0.01)
            elif key == ord('-') or key == ord('_'):
                self.phone_conf = max(0.1, self.phone_conf - 0.05)
            elif key == ord('=') or key == ord('+'):
                self.phone_conf = min(0.9, self.phone_conf + 0.05)
            elif key == ord('x'):
                self.cooldown = max(1, self.cooldown - 1)
                self.alarm.set_cooldown(self.cooldown)
            elif key == ord('c'):
                self.cooldown = min(30, self.cooldown + 1)
                self.alarm.set_cooldown(self.cooldown)
            elif key == ord('s'):
                cfg = {
                    'ear_threshold': self.ear_threshold,
                    'ear_consec': self.ear_consec,
                    'phone_conf': self.phone_conf,
                    'cooldown': self.cooldown,
                    'yolo_model': self.yolo.model if hasattr(self.yolo, 'model') else None
                }
                with open('monitor_config.json', 'w') as f:
                    json.dump(cfg, f, indent=2)
                print('Saved monitor_config.json')
            elif key == ord('r'):
                # reset to defaults
                self.ear_threshold = EAR_THRESHOLD
                self.ear_consec = EAR_CONSEC_FRAMES
                self.phone_conf = PHONE_CONF
                self.cooldown = PHONE_COOLDOWN
                self.alarm.set_cooldown(self.cooldown)

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Driver Monitor')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--yolo', type=str, default=None, help='YOLO model file')
    parser.add_argument('--ear-threshold', type=float, default=None)
    parser.add_argument('--ear-frames', type=int, default=None)
    parser.add_argument('--phone-conf', type=float, default=None)
    parser.add_argument('--cooldown', type=float, default=None)
    parser.add_argument('--imgsz', type=int, default=None)
    args = parser.parse_args()

    # Load saved config if present; CLI args override saved values when provided
    cfg_path = os.path.join(os.path.dirname(__file__), 'monitor_config.json')
    saved = {}
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, 'r') as f:
                saved = json.load(f)
            print('Loaded monitor_config.json')
        except Exception as e:
            print('Failed to load monitor_config.json:', e)

    # Resolve final parameters: CLI > saved config > defaults
    yolo_model = args.yolo if args.yolo is not None else saved.get('yolo_model', 'yolov8n.pt')
    ear_threshold = args.ear_threshold if args.ear_threshold is not None else saved.get('ear_threshold', EAR_THRESHOLD)
    ear_frames = args.ear_frames if args.ear_frames is not None else saved.get('ear_consec', EAR_CONSEC_FRAMES)
    phone_conf = args.phone_conf if args.phone_conf is not None else saved.get('phone_conf', PHONE_CONF)
    cooldown = args.cooldown if args.cooldown is not None else saved.get('cooldown', PHONE_COOLDOWN)
    imgsz = args.imgsz if args.imgsz is not None else saved.get('imgsz', 640)

    m = Monitor(camera_index=args.camera, yolo_model=yolo_model,
                ear_threshold=ear_threshold, ear_consec=ear_frames,
                phone_conf=phone_conf, cooldown=cooldown,
                imgsz=imgsz)

    # Print startup config
    print('\n' + '='*60)
    print('DRIVER MONITOR - CONFIGURATION')
    print('='*60)
    print(f'YOLO Model:        {yolo_model}')
    print(f'EAR Threshold:     {ear_threshold:.3f}')
    print(f'EAR Frames:        {ear_frames}')
    print(f'Phone Confidence:  {phone_conf:.2f}')
    print(f'Alarm Cooldown:    {cooldown}s')
    print(f'Camera:            {args.camera}')
    print('='*60)
    print('Keyboard Controls:')
    print('  [/] : EAR threshold -, +')
    print('  -/+ : Phone confidence -, +')
    print('  x/c : Cooldown -, +')
    print('  s   : Save config')
    print('  r   : Reset to defaults')
    print('  q   : Quit')
    print('='*60 + '\n')

    m.run()
