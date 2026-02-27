from flask import Flask, render_template, request, redirect, url_for, flash

import pandas as pd

import os

from werkzeug.utils import secure_filename

import threading

import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from traffic_monitor import process_traffic_video



app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'uploads'

app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size



# Create uploads directory if it doesn't exist

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)



ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}



def allowed_file(filename):

    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS



@app.route("/")

def dashboard():



    try:

        df = pd.read_excel("traffic_data.xlsx")



        total_records = len(df)



        if total_records > 0:

            avg_speed = round(df["Speed_km_h"].mean(),2)

            accidents = df["Accident_Detected"].sum()

        else:

            avg_speed = 0

            accidents = 0



    except:

        total_records = 0

        avg_speed = 0

        accidents = 0



    return render_template(

        "dashboard.html",

        total_records=total_records,

        avg_speed=avg_speed,

        accidents=accidents,

        message=request.args.get('message'),

        message_type=request.args.get('message_type')

    )



@app.route("/upload", methods=["POST"])

def upload_video():

    if 'video' not in request.files:

        return redirect(url_for('dashboard', message='No video file selected', message_type='error'))

    

    file = request.files['video']

    

    if file.filename == '':

        return redirect(url_for('dashboard', message='No video file selected', message_type='error'))

    

    if file and allowed_file(file.filename):

        filename = secure_filename(file.filename)

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        file.save(filepath)

        

        # Start processing the video in a separate thread

        def process_video():

            try:

                success = process_traffic_video(filepath)

                if success:

                    print(f" Successfully processed {filename}")

                else:

                    print(f" Failed to process {filename}")

            except Exception as e:

                print(f" Error processing video: {str(e)}")

        

        # Run processing in background

        processing_thread = threading.Thread(target=process_video)

        processing_thread.daemon = True

        processing_thread.start()

        

        return redirect(url_for('dashboard', 

                              message=f'Video "{filename}" uploaded successfully! Processing started in background.', 

                              message_type='success'))

    else:

        return redirect(url_for('dashboard', 

                              message='Invalid file type. Please upload a video file (MP4, AVI, MOV, etc.)', 

                              message_type='error'))



if __name__ == "__main__":

    app.run(debug=True)