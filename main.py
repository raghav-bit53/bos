from fastapi import FastAPI, UploadFile, File, BackgroundTasks
import cv2
import numpy as np
import base64

# Import your new engine and database functions
from bos_engine import BOSEngine
from database import init_db, log_gas_shift

app = FastAPI(title="BOS API")
init_db()

print("Initializing BOS Engine...")
engine = BOSEngine()
print("Engine Ready!")

@app.get("/")
async def root():
    return {"message": "BOS AI is running!"}

@app.post("/api/process")
async def process_frame(background_tasks: BackgroundTasks, ref: UploadFile = File(...), live: UploadFile = File(...)):
    ref_bytes = await ref.read()
    live_bytes = await live.read()
    
    ref_img = cv2.imdecode(np.frombuffer(ref_bytes, np.uint8), cv2.IMREAD_COLOR)
    live_img = cv2.imdecode(np.frombuffer(live_bytes, np.uint8), cv2.IMREAD_COLOR)

    # 1. Process frames using the new bos_engine.py logic
    heatmap, detections = engine.process_frames(ref_img, live_img, min_area=150)

    # 2. Database Logging
    if detections:
        # If gas is detected, log the highest confidence score
        max_conf = max([d['confidence'] for d in detections]) * 100
        background_tasks.add_task(log_gas_shift, float(max_conf), float(len(detections)))

    # 3. Send the Inferno heatmap (with green bounding boxes) back to camera
    _, buffer = cv2.imencode('.jpg', heatmap)
    return {"result_image": base64.b64encode(buffer).decode('utf-8')}
