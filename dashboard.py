from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import pandas as pd
import os
from werkzeug.utils import secure_filename
import subprocess
from datetime import datetime
import time

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Track upload sessions
UPLOAD_RECORDS_FILE = 'upload_records.xlsx'

def init_upload_records():
    """Initialize upload records file if it doesn't exist"""
    if not os.path.exists(UPLOAD_RECORDS_FILE):
        df = pd.DataFrame(columns=[
            "Upload_Time",
            "Video_Name", 
            "Total_Vehicles",
            "Avg_Speed",
            "Accidents",
            "Status",
            "Object_Detections"
        ])
        with pd.ExcelWriter(UPLOAD_RECORDS_FILE, engine='openpyxl') as writer:
            df.to_excel(writer, index=False)

def save_upload_record(video_name, total_vehicles, avg_speed, accidents, status, object_detections=None):
    """Save upload record to upload_records.xlsx"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            new_record = pd.DataFrame([{
                "Upload_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Video_Name": video_name,
                "Total_Vehicles": total_vehicles,
                "Avg_Speed": avg_speed,
                "Accidents": accidents,
                "Status": status,
                "Object_Detections": str(object_detections) if object_detections else "[]"
            }])
            
            # Try to read existing file
            try:
                existing = pd.read_excel(UPLOAD_RECORDS_FILE, engine='openpyxl')
                updated = pd.concat([existing, new_record], ignore_index=True)
            except FileNotFoundError:
                updated = new_record
            except PermissionError:
                if attempt < max_retries - 1:
                    time.sleep(0.5)  # Wait 500ms before retry
                    continue
                else:
                    raise
            
            # Write to file with retry logic
            with pd.ExcelWriter(UPLOAD_RECORDS_FILE, engine='openpyxl', mode='w') as writer:
                updated.to_excel(writer, index=False)
            break
            
        except PermissionError as e:
            if attempt < max_retries - 1:
                time.sleep(0.5)
                continue
            else:
                print(f"Error saving upload record after {max_retries} attempts: {e}")
                # Create backup file if main file is locked
                backup_file = UPLOAD_RECORDS_FILE.replace('.xlsx', f'_backup_{int(time.time())}.xlsx')
                try:
                    new_record.to_excel(backup_file, index=False)
                    print(f"Saved to backup file: {backup_file}")
                except:
                    pass
                return False
        except Exception as e:
            print(f"Error saving upload record: {e}")
            return False
    return True

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def dashboard():
    message = request.args.get('message')
    message_type = request.args.get('message_type', 'success')

    # Initialize upload records file
    init_upload_records()

    # Get upload records
    try:
        upload_df = pd.read_excel(UPLOAD_RECORDS_FILE, engine='openpyxl')
        
        # Parse object detections from string to list
        upload_df['Object_Detections'] = upload_df['Object_Detections'].apply(
            lambda x: eval(x) if isinstance(x, str) and x.startswith('[') else []
        )
        
        upload_records = upload_df.to_dict('records')
        upload_total = len(upload_df)
        
        # Calculate upload stats
        if upload_total > 0:
            upload_avg_speed = round(upload_df["Avg_Speed"].mean(), 2)
            upload_accidents = upload_df["Accidents"].sum()
        else:
            upload_avg_speed = 0
            upload_accidents = 0
    except FileNotFoundError:
        upload_records = []
        upload_total = 0
        upload_avg_speed = 0
        upload_accidents = 0
    except PermissionError:
        upload_records = []
        upload_total = 0
        upload_avg_speed = 0
        upload_accidents = 0
        print(f"Permission denied accessing {UPLOAD_RECORDS_FILE}. File may be locked.")
    except Exception as e:
        upload_records = []
        upload_total = 0
        upload_avg_speed = 0
        upload_accidents = 0
        print(f"Error reading upload records: {e}")

    # Get all traffic data for Excel export
    try:
        df = pd.read_excel("traffic_data.xlsx")
        total_records = len(df)
        
        # Calculate unique vehicles
        unique_vehicles = df['Vehicle_ID'].nunique() if len(df) > 0 else 0

        if total_records > 0:
            avg_speed = round(df["Speed_km_h"].mean(),2)
            accidents = df["Accident_Detected"].sum()
        else:
            avg_speed = 0
            accidents = 0

    except:
        total_records = 0
        unique_vehicles = 0
        avg_speed = 0
        accidents = 0

    return render_template(
        "dashboard.html",
        upload_records=upload_records,
        upload_total=upload_total,
        upload_avg_speed=upload_avg_speed,
        upload_accidents=upload_accidents,
        total_records=total_records,
        unique_vehicles=unique_vehicles,
        avg_speed=avg_speed,
        accidents=accidents,
        message=message,
        message_type=message_type
    )

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        flash('No video file selected')
        return redirect(url_for('dashboard', message='No video file selected', message_type='error'))
    
    file = request.files['video']
    
    if file.filename == '':
        flash('No video file selected')
        return redirect(url_for('dashboard', message='No video file selected', message_type='error'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Process the uploaded video using virtual environment Python
            venv_python = os.path.join(os.getcwd(), 'venv', 'Scripts', 'python.exe')
            result = subprocess.run([venv_python, 'traffic_monitor_function.py', filepath], 
                                  capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                # Get traffic data after processing
                try:
                    df = pd.read_excel("traffic_data.xlsx")
                    total_vehicles = len(df)
                    avg_speed = round(df["Speed_km_h"].mean(), 2) if len(df) > 0 else 0
                    accidents = df["Accident_Detected"].sum() if len(df) > 0 else 0
                    
                    # Get detailed object detections
                    object_detections = []
                    if len(df) > 0:
                        # Get unique vehicle IDs and their details including vehicle type
                        vehicle_data = df.groupby('Vehicle_ID').agg({
                            'Speed_km_h': ['mean', 'max', 'min'],
                            'Accident_Detected': 'max',
                            'Timestamp': ['min', 'max'],
                            'Vehicle_Type': 'first'  # Get the vehicle type
                        }).round(2)
                        
                        for vehicle_id in vehicle_data.index:
                            vehicle_info = {
                                'id': int(vehicle_id),
                                'vehicle_type': str(vehicle_data.loc[vehicle_id, ('Vehicle_Type', 'first')]),
                                'avg_speed': float(vehicle_data.loc[vehicle_id, ('Speed_km_h', 'mean')]),
                                'max_speed': float(vehicle_data.loc[vehicle_id, ('Speed_km_h', 'max')]),
                                'min_speed': float(vehicle_data.loc[vehicle_id, ('Speed_km_h', 'min')]),
                                'accident_involved': bool(vehicle_data.loc[vehicle_id, ('Accident_Detected', 'max')]),
                                'first_seen': str(vehicle_data.loc[vehicle_id, ('Timestamp', 'min')]),
                                'last_seen': str(vehicle_data.loc[vehicle_id, ('Timestamp', 'max')])
                            }
                            object_detections.append(vehicle_info)
                            
                except:
                    total_vehicles = 0
                    avg_speed = 0
                    accidents = 0
                    object_detections = []
                
                # Save upload record with detailed object detections
                if save_upload_record(filename, total_vehicles, avg_speed, accidents, "Success", object_detections):
                    return redirect(url_for('dashboard', 
                                          message=f'Video "{filename}" processed successfully!', 
                                          message_type='success'))
                else:
                    return redirect(url_for('dashboard', 
                                          message=f'Video processed but failed to save upload record. Check console for details.', 
                                          message_type='warning'))
            else:
                # Save failed upload record
                save_upload_record(filename, 0, 0, 0, "Failed")
                return redirect(url_for('dashboard', 
                                      message=f'Error processing video: {result.stderr}', 
                                      message_type='error'))
        except subprocess.TimeoutExpired:
            return redirect(url_for('dashboard', 
                                  message='Video processing timed out. Please try a shorter video.', 
                                  message_type='error'))
        except Exception as e:
            return redirect(url_for('dashboard', 
                                  message=f'Error: {str(e)}', 
                                  message_type='error'))
    else:
        return redirect(url_for('dashboard', 
                              message='Invalid file type. Please upload a video file.', 
                              message_type='error'))

@app.route('/export_all')
def export_all_records():
    """Export all traffic records to Excel"""
    try:
        df = pd.read_excel("traffic_data.xlsx")
        
        # Create a download filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        export_filename = f"traffic_data_export_{timestamp}.xlsx"
        
        # Save to temporary file for download
        export_path = os.path.join(app.config['UPLOAD_FOLDER'], export_filename)
        with pd.ExcelWriter(export_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False)
        
        return redirect(url_for('dashboard', 
                              message=f'All records exported to {export_filename}', 
                              message_type='success'))
    except Exception as e:
        return redirect(url_for('dashboard', 
                              message=f'Error exporting records: {str(e)}', 
                              message_type='error'))

if __name__ == "__main__":
    app.run(debug=True)