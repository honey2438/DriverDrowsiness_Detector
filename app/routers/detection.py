from fastapi import APIRouter, Request, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import cv2
import mediapipe as mp
import time
from ultralytics import YOLO
import threading
import winsound
import base64
import asyncio
import os
import logging

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Suppress Mediapipe warnings
logging.getLogger('mediapipe').setLevel(logging.ERROR)

router = APIRouter()

templates_dir = os.path.join(os.path.dirname(__file__), "../../templates")
templates = Jinja2Templates(directory=templates_dir)

# Load YOLOv8 model
model_path = os.path.join(os.path.dirname(__file__), "../../yolov8n.pt")
model = YOLO(model_path)

# Mediapipe for eye detection
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

# Thresholds
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 20
COUNTER = 0
ALARM_ON = False
last_alert_time = 0
ALERT_INTERVAL = 2
last_phone_alert = 0
last_seatbelt_alert = 0

def alert(type):
    winsound.Beep(1000, 1000)
    # For web, perhaps send alert to frontend instead of playing sound

def eye_aspect_ratio(landmarks, eye_indices):
    p1 = landmarks[eye_indices[0]]
    p2 = landmarks[eye_indices[1]]
    p3 = landmarks[eye_indices[2]]
    p4 = landmarks[eye_indices[3]]
    p5 = landmarks[eye_indices[4]]
    p6 = landmarks[eye_indices[5]]

    vertical1 = ((p2.x - p6.x) ** 2 + (p2.y - p6.y) ** 2) ** 0.5
    vertical2 = ((p3.x - p5.x) ** 2 + (p3.y - p5.y) ** 2) ** 0.5
    horizontal = ((p1.x - p4.x) ** 2 + (p1.y - p4.y) ** 2) ** 0.5

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

@router.get("/", response_class=HTMLResponse)
async def get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global COUNTER, ALARM_ON, last_alert_time, last_phone_alert, last_seatbelt_alert
    await websocket.accept()
    cap = cv2.VideoCapture(0)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame as before
            results = model(frame, conf=0.5)
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    label = model.names[cls_id]
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                    cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                    if label in ["cell phone", "seat belt"]:
                        if label == "cell phone":
                            cv2.putText(frame, "ALERT: Phone Use!", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                            if time.time() - last_phone_alert > ALERT_INTERVAL:
                                await websocket.send_text("alert:cell phone")
                                last_phone_alert = time.time()
                        elif label == "seat belt":
                            cv2.putText(frame, "No Seatbelt Detected!", (50,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                            if time.time() - last_seatbelt_alert > ALERT_INTERVAL:
                                await websocket.send_text("alert:seat belt")
                                last_seatbelt_alert = time.time()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    leftEAR = eye_aspect_ratio(face_landmarks.landmark, LEFT_EYE)
                    rightEAR = eye_aspect_ratio(face_landmarks.landmark, RIGHT_EYE)
                    ear = (leftEAR + rightEAR) / 2.0

                    if ear < EYE_AR_THRESH:
                        COUNTER += 1
                        if COUNTER >= EYE_AR_CONSEC_FRAMES:
                            if not ALARM_ON:
                                ALARM_ON = True
                                await websocket.send_text("alert:drowsiness")
                                last_alert_time = time.time()
                            elif time.time() - last_alert_time > ALERT_INTERVAL:
                                await websocket.send_text("alert:drowsiness")
                                last_alert_time = time.time()
                            cv2.putText(frame, "ALERT: Drowsiness!", (50,150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
                    else:
                        COUNTER = 0
                        ALARM_ON = False

            # Encode frame as JPEG
            _, buffer = cv2.imencode('.jpg', frame)
            frame_data = base64.b64encode(buffer).decode('utf-8')
            await websocket.send_text(f"frame:{frame_data}")

            await asyncio.sleep(0.1)  # Adjust for frame rate
    except Exception as e:
        print(e)
    finally:
        cap.release()
