from ultralytics import YOLO
import cv2
import numpy as np

# Load a model
model = YOLO("models/yolo11n-pose.pt")  # load an official model

# Open video file
cap = cv2.VideoCapture("data/鸡你太美.mp4")

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output/鸡你太美.mp4', fourcc, fps, (width, height))

# Process frames
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame)
    annotated_frame = results[0].plot()
    out.write(annotated_frame)

# Release everything
cap.release()
out.release()
