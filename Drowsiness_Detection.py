import os
import platform
import threading

from scipy.spatial import distance
from imutils import face_utils
import imutils
import dlib
import cv2
import numpy as np

# try to import a simple playback library; if unavailable we'll fall back to system beep
_HAS_PLAYSOUND = False
try:
    from playsound3 import playsound
    _HAS_PLAYSOUND = True
except ImportError:
    try:
        # some systems use playsound3 package
        from playsound3 import playsound
        _HAS_PLAYSOUND = True
    except ImportError:
        _HAS_PLAYSOUND = False

# attempt to import simpleaudio for precise control (loop/stop)
try:
    import simpleaudio as sa
    _HAS_SIMPLEAUDIO = True
except ImportError:
    _HAS_SIMPLEAUDIO = False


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

# optional alarm sound file; leave None to use simple beep
ALERT_SOUND = "assets/alarm.wav"

# helper to play an alert tone

_play_obj = None
_stop_event = threading.Event()
sound_obj = None

def playalert():
    global sound_obj

    if not sound_obj or not sound_obj.is_alive():
        sound_obj = playsound(ALERT_SOUND, block=False)

def stop_alert_sound():
    global sound_obj

    if sound_obj:
        sound_obj.stop()
        
def _play_blocking():
    """Play a single copy of the alert sound, blocking until finished."""
    if ALERT_SOUND and os.path.exists(ALERT_SOUND):
        if _HAS_SIMPLEAUDIO:
            try:
                # sound_obj = playsound(ALERT_SOUND,block=False)
                playalert()
                #wave_obj = sa.WaveObject.from_wave_file(ALERT_SOUND)
                #play_obj = wave_obj.play()
                #play_obj.wait_done()
                return
            except Exception:
                pass
        if _HAS_PLAYSOUND:
            try:
                playalert()
                return
            except Exception:
                pass
    # fallback beep (blocking)
    if platform.system() == "Windows":
        try:
            import winsound
            winsound.Beep(1000, 500)
            return
        except Exception:
            pass
    print("\a", end="", flush=True)


def _alert_loop():
    """Loop the alert sound until _stop_event is set."""
    while not _stop_event.is_set():
        _play_blocking()


def start_alert():
    """Begin looping alarm in a background thread."""
    global _play_obj
    if not _stop_event.is_set():
        _stop_event.set()  # clear any previous state
    _stop_event.clear()
    t = threading.Thread(target=_alert_loop, daemon=True)
    t.start()


def stop_alert():
    """Signal the alert loop to stop."""
    _stop_event.set()
    
    stop_alert_sound()
    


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
alerting = False  # whether alarm is currently playing

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame")
            break
            
        frame = imutils.resize(frame, width=700)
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
                    # if we just entered the alert state, start the alarm loop
                    if not alerting:
                        alerting = True
                        start_alert()

            else:
                # eyes opened again while counting; reset counter and stop alarm
                flag = 0
                stop_alert()

                if alerting:
                    alerting = False
                    
                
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

