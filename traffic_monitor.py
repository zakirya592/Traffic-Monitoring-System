import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import math
import os
import sys

# ===============================
# 1. Load YOLO Model (CPU Friendly)
# ===============================
model = YOLO("yolov8n.pt")

# ===============================
# 2. Load Video - Accept command line argument or default to traffic.mp4
# ===============================
if len(sys.argv) > 1:
    video_file = sys.argv[1]
    if not os.path.exists(video_file):
        print(f"Error: Video file '{video_file}' not found")
        sys.exit(1)
else:
    video_file = "traffic.mp4"

cap = cv2.VideoCapture(video_file)

if not cap.isOpened():
    print(f"Error: Could not open video file '{video_file}'")
    sys.exit(1)

print(f"Processing video: {video_file}")

excel_file = "traffic_data.xlsx"

# ===============================
# 3. Create Excel File if Not Exists
# ===============================
if not os.path.exists(excel_file):
    df = pd.DataFrame(columns=[
        "Timestamp",
        "Vehicle_ID",
        "Vehicle_Type",
        "Speed_km_h",
        "Accident_Detected"
    ])
    df.to_excel(excel_file, index=False)

# ===============================
# 4. Store Object Data
# ===============================
object_positions = {}
object_speeds = {}
vehicle_types = {}  # Store vehicle type for each object ID

FPS = cap.get(cv2.CAP_PROP_FPS)

# ===============================
# 5. Speed Calculation Function
# ===============================
def calculate_speed(p1, p2):
    distance = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
    speed = distance * FPS * 0.05  # scale factor
    return round(speed, 2)

frame_count = 0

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

        for box, obj_id, cls in zip(boxes.xyxy, boxes.id, boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            obj_id = int(obj_id)
            class_id = int(cls)
            
            # COCO class names for vehicles
            class_names = {
                0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 
                5: 'bus', 6: 'truck', 7: 'traffic light', 8: 'stop sign'
            }
            
            vehicle_type = class_names.get(class_id, 'unknown')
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
            vehicle_types[obj_id] = vehicle_type  # Store vehicle type

            # Draw Bounding Box with color based on vehicle type
            if vehicle_type == 'car':
                color = (0, 255, 0)  # Green
            elif vehicle_type == 'motorcycle':
                color = (255, 0, 0)  # Blue
            elif vehicle_type == 'bus':
                color = (0, 0, 255)  # Red
            elif vehicle_type == 'truck':
                color = (255, 255, 0)  # Cyan
            elif vehicle_type == 'bicycle':
                color = (255, 0, 255)  # Magenta
            else:
                color = (128, 128, 128)  # Gray
            
            cv2.rectangle(frame, (x1,y1),(x2,y2),color,2)
            cv2.putText(frame,f"{vehicle_type.upper()} ID:{obj_id}",
                        (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,color,2)

            # Speed display removed from frame

    # Count vehicles in current frame
    current_frame_vehicles = {'car': 0, 'motorcycle': 0, 'bus': 0, 'truck': 0, 'bicycle': 0}
    for r in results:
        boxes = r.boxes
        if boxes.cls is not None:
            for cls in boxes.cls:
                class_id = int(cls)
                class_names = {
                    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 
                    5: 'bus', 6: 'truck', 7: 'traffic light', 8: 'stop sign'
                }
                vehicle_type = class_names.get(class_id, 'unknown')
                if vehicle_type in current_frame_vehicles:
                    current_frame_vehicles[vehicle_type] += 1
    
    # Display vehicle counts at the top of the window
    y_offset = 30
    cv2.putText(frame, "VEHICLE COUNTS", (10, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    y_offset += 30
    cv2.putText(frame, f"Cars: {current_frame_vehicles['car']}", (10, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    y_offset += 25
    cv2.putText(frame, f"Bikes: {current_frame_vehicles['motorcycle']}", (10, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    
    y_offset += 25
    cv2.putText(frame, f"Buses: {current_frame_vehicles['bus']}", (10, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    y_offset += 25
    cv2.putText(frame, f"Trucks: {current_frame_vehicles['truck']}", (10, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    y_offset += 25
    cv2.putText(frame, f"Bicycles: {current_frame_vehicles['bicycle']}", (10, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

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
    if frame_count % 30 == 0:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for vid, speed in object_speeds.items():
            vehicle_type = vehicle_types.get(vid, 'unknown')
            new_data = pd.DataFrame([{
                "Timestamp": timestamp,
                "Vehicle_ID": vid,
                "Vehicle_Type": vehicle_type,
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

print("✅ Data saved in traffic_data.xlsx")