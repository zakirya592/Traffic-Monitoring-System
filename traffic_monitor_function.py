import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import math
import os
import sys
import time

def save_traffic_data(excel_file, new_data):
    """Save traffic data with retry logic"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Try to read existing file
            try:
                existing = pd.read_excel(excel_file, engine='openpyxl')
                updated = pd.concat([existing, new_data], ignore_index=True)
            except FileNotFoundError:
                updated = new_data
            except PermissionError:
                if attempt < max_retries - 1:
                    time.sleep(0.5)
                    continue
                else:
                    raise
            
            # Write to file
            with pd.ExcelWriter(excel_file, engine='openpyxl', mode='w') as writer:
                updated.to_excel(writer, index=False)
            break
            
        except PermissionError as e:
            if attempt < max_retries - 1:
                time.sleep(0.5)
                continue
            else:
                print(f"Error saving traffic data after {max_retries} attempts: {e}")
                # Create backup file
                backup_file = excel_file.replace('.xlsx', f'_backup_{int(time.time())}.xlsx')
                try:
                    new_data.to_excel(backup_file, index=False)
                    print(f"Saved traffic data to backup: {backup_file}")
                except:
                    pass
                return False
        except Exception as e:
            print(f"Error updating Excel file: {e}")
            return False
    return True

def process_traffic_video(video_path):
    """
    Process a traffic video file and detect vehicles, calculate speeds, and detect accidents
    """
    # Load YOLO Model
    model = YOLO("yolov8n.pt")
    
    # Load Video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return False
    
    excel_file = "traffic_data.xlsx"
    
    # Create Excel File if Not Exists
    if not os.path.exists(excel_file):
        df = pd.DataFrame(columns=[
            "Timestamp",
            "Vehicle_ID", 
            "Vehicle_Type",
            "Speed_km_h",
            "Accident_Detected"
        ])
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            df.to_excel(writer, index=False)
    
    # Store Object Data
    object_positions = {}
    object_speeds = {}
    vehicle_types = {}  # Store vehicle type for each object ID
    
    FPS = cap.get(cv2.CAP_PROP_FPS)
    if FPS == 0:
        FPS = 30  # Default FPS if not detected
    
    # Speed Calculation Function
    def calculate_speed(p1, p2):
        distance = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
        speed = distance * FPS * 0.05  # scale factor
        return round(speed, 2)
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing video: {video_path}")
    print(f"Total frames: {total_frames}, FPS: {FPS}")
    
    # Main Loop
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
        
        # Display frame (optional - comment out for headless processing)
        cv2.imshow("Smart Traffic AI", frame)
        
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        
        # Save Data Every 30 Frames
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
                
                # Use the new save function with retry logic
                if not save_traffic_data(excel_file, new_data):
                    print(f"Failed to save traffic data for vehicle {vid}")
                    # Continue processing even if save fails
        
        # Progress indicator
        if frame_count % 100 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Progress: {progress:.1f}%")
    
    cap.release()
    cv2.destroyAllWindows()
    
    print("✅ Video processing completed. Data saved in traffic_data.xlsx")
    return True

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python traffic_monitor_function.py <video_file_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found")
        sys.exit(1)
    
    success = process_traffic_video(video_path)
    sys.exit(0 if success else 1)
