import os
import platform
import time
import sys

from scipy.spatial import distance
from imutils import face_utils
import imutils
import dlib
import cv2
import numpy as np

# determine if running on a Raspberry Pi (ARM Linux)
IS_RPI = False
if platform.system() == "Linux":
    machine = platform.machine().lower()
    if "arm" in machine or "aarch" in machine:
        IS_RPI = True

# try to import the PiCamera libraries if we think we are on an RPi
if IS_RPI:
    try:
        from picamera.array import PiRGBArray
        from picamera import PiCamera
    except ImportError:
        print("Warning: picamera module not found, falling back to cv2.VideoCapture.")
        IS_RPI = False

# use an absolute model path relative to this script so the code works
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "shape_predictor_68_face_landmarks.dat")

def eye_aspect_ratio(eye):
	"""Calculate the eye aspect ratio (EAR) for drowsiness detection.
	
	Args:
		eye: NumPy array of (x, y) coordinates of eye landmarks
		
	Returns:
		float: Eye aspect ratio value
	"""
	A = distance.euclidean(eye[1], eye[5])
	B = distance.euclidean(eye[2], eye[4])
	C = distance.euclidean(eye[0], eye[3])
	ear = (A + B) / (2.0 * C)
	return ear

# Configuration parameters
DROWSINESS_THRESHOLD = 0.25
FRAME_CHECK_THRESHOLD = 20

# Initialize detectors
print(f"Loading facial landmark predictor from {MODEL_PATH}")
detect = dlib.get_frontal_face_detector()
try:
    predict = dlib.shape_predictor(MODEL_PATH)
except Exception as e:
    print(f"Error loading shape predictor model: {e}")
    print(f"Please ensure the file exists at {MODEL_PATH}")
    sys.exit(1)

# Get facial landmarks indices
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# helper for processing a single frame
flag = 0

def process_frame(frame):
    global flag
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    subjects = detect(gray, 0)

    for subject in subjects:
        shape = predict(gray, subject)
        shape = face_utils.shape_to_np(shape)
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        if ear < DROWSINESS_THRESHOLD:
            flag += 1
            print(f"Low EAR detected: {ear:.2f}, Frame count: {flag}")

            if flag >= FRAME_CHECK_THRESHOLD:
                cv2.putText(frame, "ALERT: DROWSINESS DETECTED!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "ALERT: DROWSINESS DETECTED!", (10, 325),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            flag = 0

    cv2.imshow("Drowsiness Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        return False
    return True

# choose and run capture loop based on environment
if IS_RPI:
    print("Raspberry Pi detected, initializing PiCamera...")
    camera = PiCamera()
    camera.resolution = (320, 240)
    camera.framerate = 24
    rawCapture = PiRGBArray(camera, size=camera.resolution)
    time.sleep(0.1)  # camera warm-up
    try:
        for f in camera.capture_continuous(rawCapture, format="bgr", use_video_port=True):
            frame = f.array
            if not process_frame(frame):
                break
            rawCapture.truncate(0)
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        camera.close()
        cv2.destroyAllWindows()
        print("PiCamera released")
else:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video capture device")
        sys.exit(1)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame")
                break

            if not process_frame(frame):
                break
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Video capture released")

