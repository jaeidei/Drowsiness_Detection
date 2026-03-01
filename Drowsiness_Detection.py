from scipy.spatial import distance
from imutils import face_utils
import imutils
import dlib
import cv2
import numpy as np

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
MODEL_PATH = "models/shape_predictor_68_face_landmarks.dat"

# Initialize detectors
detect = dlib.get_frontal_face_detector()
try:
	predict = dlib.shape_predictor(MODEL_PATH)
except RuntimeError as e:
	print(f"Error loading shape predictor model: {e}")
	print(f"Please ensure {MODEL_PATH} exists")
	exit(1)

# Get facial landmarks indices
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# Initialize video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
	print("Error: Could not open video capture device")
	exit(1)

flag = 0

try:
	while True:
		ret, frame = cap.read()
		if not ret:
			print("Error: Failed to read frame")
			break
			
		frame = imutils.resize(frame, width=450)
		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		subjects = detect(gray, 0)
		
		for subject in subjects:
			shape = predict(gray, subject)
			shape = face_utils.shape_to_np(shape)  # Converting to NumPy Array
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
			break

except KeyboardInterrupt:
	print("Interrupted by user")
	
finally:
	cv2.destroyAllWindows()
	cap.release()
	print("Video capture released")

