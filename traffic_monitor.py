import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import math
import os
import sys
import json

def update_status(status_file, status):
    """Update processing status to JSON file"""
    try:
        with open(status_file, 'w') as f:
            json.dump(status, f)
    except Exception as e:
        print(f"Error updating status: {e}")

def process_traffic_video(video_path, status_file=None):
    # ===============================
    # 1. Load YOLO Model (CPU Friendly)
    # ===============================
    model = YOLO("yolov8n.pt")
    
    # Update status: Processing started
    if status_file:
        update_status(status_file, {
            'status': 'processing',
            'message': 'Video processing started...',
            'progress': 0
        })

    # ===============================
    # 2. Load Video
    # ===============================
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file {video_path}")
        return False

    excel_file = "traffic_data.xlsx"

    # ===============================
    # 3. Create Excel File if Not Exists
    # ===============================
    if not os.path.exists(excel_file):
        df = pd.DataFrame(columns=[
            "Timestamp",
            "Vehicle_ID",
            "Speed_km_h",
            "Accident_Detected"
        ])
        df.to_excel(excel_file, index=False)

    # ===============================
    # 4. Store Object Data
    # ===============================
    object_positions = {}
    object_speeds = {}

    FPS = cap.get(cv2.CAP_PROP_FPS)
    
    if FPS == 0:
        FPS = 30  # Default fallback

    # ===============================
    # 5. Speed Calculation Function
    # ===============================
    def calculate_speed(p1, p2):
        distance = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
        speed = distance * FPS * 0.05  # scale factor
        return round(speed, 2)

    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"🎥 Processing video: {video_path}")
    print(f"📊 Total frames: {total_frames}, FPS: {FPS}")

    # ===============================
    # 6. Main Loop
    # ===============================
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, persist=True)
        accident_detected = False

        for r in results:
            boxes = r.boxes

            if boxes.id is None:
                continue

            for box, obj_id in zip(boxes.xyxy, boxes.id):
                x1, y1, x2, y2 = map(int, box)
                obj_id = int(obj_id)

                center = ((x1+x2)//2, (y1+y2)//2)

                if obj_id in object_positions:
                    previous_center = object_positions[obj_id]
                    speed = calculate_speed(previous_center, center)
                    previous_speed = object_speeds.get(obj_id, 0)

                    object_speeds[obj_id] = speed

                    # Accident Detection Logic
                    if previous_speed > 40 and speed < 5:
                        accident_detected = True

                object_positions[obj_id] = center

                # Draw Bounding Box
                cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(frame,f"ID:{obj_id}",
                            (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,(0,255,0),2)

                if obj_id in object_speeds:
                    cv2.putText(frame,
                                f"Speed:{object_speeds[obj_id]} km/h",
                                (x1,y2+20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,(255,0,0),2)

        # Show Accident Alert
        if accident_detected:
            cv2.putText(frame,"ACCIDENT DETECTED!",
                        (50,80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,(0,0,255),3)

        cv2.imshow("Smart Traffic AI", frame)

        # ===============================
        # 7. Save Data Every 30 Frames
        # ===============================
        frame_count += 1
        
        # Update progress every 30 frames
        if frame_count % 30 == 0 and status_file:
            progress = int((frame_count / total_frames) * 100)
            update_status(status_file, {
                'status': 'processing',
                'message': f'Processing... {progress}% complete',
                'progress': progress
            })
        
        if frame_count % 30 == 0:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            for vid, speed in object_speeds.items():
                new_data = pd.DataFrame([{
                    "Timestamp": timestamp,
                    "Vehicle_ID": vid,
                    "Speed_km_h": speed,
                    "Accident_Detected": accident_detected
                }])

                existing = pd.read_excel(excel_file)
                updated = pd.concat([existing,new_data],ignore_index=True)
                updated.to_excel(excel_file,index=False)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Processing complete for {video_path}")
    print("✅ Data saved in traffic_data.xlsx")
    
    # Update status: Complete
    if status_file:
        update_status(status_file, {
            'status': 'complete',
            'message': 'Video processing complete! Refreshing page...',
            'progress': 100
        })
    
    return True

if __name__ == "__main__":
    # Allow running with command line argument
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = "traffic.mp4"  # Default fallback
    
    process_traffic_video(video_path)
