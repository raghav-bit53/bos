import cv2
import requests
import numpy as np
import base64

# --- UPDATE THIS URL TO MATCH YOUR PHONE ---
camera_url = "http://10.247.25.184:8080/video"
api_url = "http://127.0.0.1:8000/api/process"

print(f"Connecting to camera at {camera_url}...")
cap = cv2.VideoCapture(camera_url)

if not cap.isOpened():
    print("Error: Could not connect to the IP Webcam. Check your Wi-Fi and IP address.")
    exit()

print("Connection successful!")
ref_frame = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera feed lost!")
        break

    # Optional: Resize slightly to keep AI processing fast and real-time
    frame = cv2.resize(frame, (640, 480))

    if ref_frame is None:
        # State 1: Waiting for Reference
        cv2.putText(frame, "Point at pattern and press 'r' to lock.", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("BOS Live Output", frame)
    else:
        # State 2: Processing AI
        _, ref_buffer = cv2.imencode('.jpg', ref_frame)
        _, live_buffer = cv2.imencode('.jpg', frame)

        try:
            # 15.0 second timeout gives PyTorch time to warm up its first frame
            res = requests.post(
                api_url,
                files={
                    "ref": ("ref.jpg", ref_buffer.tobytes(), "image/jpeg"),
                    "live": ("live.jpg", live_buffer.tobytes(), "image/jpeg")
                },
                timeout=15.0 
            )
            data = res.json()
        except requests.exceptions.Timeout:
            print("API taking too long (Timeout). Skipping frame...")
            data = None
        except Exception as e:
            print(f"API Error: {e}")
            data = None

        # THE FIX: Safe unpacking. If API drops a frame, it safely skips it.
        if data and 'result_image' in data:
            img_data = base64.b64decode(data['result_image'])
            nparr = np.frombuffer(img_data, np.uint8)
            color_flow = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            cv2.imshow("BOS Live Output", color_flow)
        else:
            # Fallback: Briefly show raw frame while waiting to prevent crashing
            cv2.putText(frame, "AI Loading...", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("BOS Live Output", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'):
        ref_frame = frame.copy()
        print("Reference locked! Sending live frames to BOS API...")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
