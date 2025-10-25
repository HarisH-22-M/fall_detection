import cv2
import requests
import numpy as np
import streamlit as st
import tempfile

# config
API_KEY = "ayMesv3HFFDsmFO2emqv"
PROJECT_ID = "fall-detection-mbldh"
MODEL_VERSION = "1"
INFERENCE_URL = f"https://detect.roboflow.com/{PROJECT_ID}/{MODEL_VERSION}?api_key={API_KEY}"


#to run inference
def infer_frame(frame, conf_threshold):
    _, img_encoded = cv2.imencode('.jpg', frame)
    response = requests.post(
        INFERENCE_URL,
        files={"file": img_encoded.tobytes()},
        data={"confidence": conf_threshold}
    )
    if response.status_code == 200:
        preds = response.json()
        if 'predictions' in preds:
            return [p for p in preds['predictions'] if p['confidence'] >= conf_threshold]
    return []
    
def annonate_frame(frame, predictions):
    for pred in predictions:
        x,y = int(pred['x']), int(pred['y'])
        w,h = int(pred['width']), int(pred['height'])
        class_name = pred['class'].lower()
        conf = pred['confidence']

        # fliping the labels
        if class_name == 'fall':
            label,color = "stand",(0,255,0)
        elif class_name == 'stand':
            label,color = "fall",(0,0,255)
        else:
            label,color = class_name,(255,255,0)

        # draw bounding box
        cv2.rectangle(frame, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), color, 3)
        # draw label and confidence
        cv2.putText(frame, f"{label} {conf:.2f}", (x - w // 2, y - h // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return frame


st.title("Fall Detection App")

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.2, 0.05)

option = st.radio("Select Input Type:", ["Upload Video", "Use Webcam"])

if option == "Upload Video":
    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False) 
        tfile.write(uploaded_file.read())
        cap = cv2.VideoCapture(tfile.name)
        
        stframe = st.empty()
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            predictions = infer_frame(frame, conf_threshold)
            annotated_frame = annonate_frame(frame, predictions)
            
            stframe.image(annotated_frame, channels="BGR")
        
        cap.release()
elif option == "Use Webcam":
    st.write("click on start to use webcam")
    camera_input = st.camera_input("Start Webcam")

    if camera_input is not None:
        filebytes = np.asarray(bytearray(camera_input.read()), dtype=np.uint8)
        frame = cv2.imdecode(filebytes, 1)

        predictions = infer_frame(frame, conf_threshold)
        annotated_frame = annonate_frame(frame, predictions)

        st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")
        