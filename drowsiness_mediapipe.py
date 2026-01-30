"""
MediaPipe Drowsiness Detection (Webcam)
- Uses MediaPipe FaceMesh landmarks for eyes
- Computes EAR (Eye Aspect Ratio)
- Displays on-screen alert text
- Plays an alert sound using sounddevice (WAV or MP3, non-blocking)

Quit: press 'q', 'Q', or 'Esc' in the OpenCV window.

Requires:
- mediapipe 0.10.x
- opencv-python
- numpy
- sounddevice
- scipy
- pydub (for MP3 or other compressed formats)

Put an alert WAV/MP3 file in the same folder as this script and
set ALARM_SOUND_PATH accordingly.
"""

import cv2
import mediapipe as mp
import numpy as np
import threading
import time
import os

import sounddevice as sd
from scipy.io import wavfile
from pydub import AudioSegment

# ---------------------------
# Configuration / thresholds
# ---------------------------
EAR_THRESHOLD = 0.24        # below this EAR -> eyes considered closed
EAR_CONSEC_FRAMES = 15      # how many consecutive frames of low EAR to trigger alert

# Set this to your file name (WAV or MP3) in the same directory
ALARM_SOUND_PATH = "alert.mp3"  # change if needed

# Eye landmark indices (MediaPipe FaceMesh)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]

_SAMPLE_RATE = None
_ALERT_DATA = None

# ---------------------------
# Audio setup
# ---------------------------
def init_audio():
    """Load alert audio into memory (supports WAV or compressed formats via pydub)."""
    global _SAMPLE_RATE, _ALERT_DATA

    if not os.path.exists(ALARM_SOUND_PATH):
        print(f"[Audio] File not found: {ALARM_SOUND_PATH}")
        _SAMPLE_RATE, _ALERT_DATA = None, None
        return

    try:
        ext = os.path.splitext(ALARM_SOUND_PATH)[1].lower()

        if ext == ".wav":
            print(f"[Audio] Loading WAV: {ALARM_SOUND_PATH}")
            sr, data = wavfile.read(ALARM_SOUND_PATH)

            # Convert to float32 in [-1, 1]
            if data.dtype != np.float32:
                if np.issubdtype(data.dtype, np.integer):
                    max_val = np.iinfo(data.dtype).max
                    data = data.astype(np.float32) / max_val
                else:
                    data = data.astype(np.float32)

            _SAMPLE_RATE = sr
            _ALERT_DATA = data

        else:
            # Fallback: use pydub for MP3/other compressed formats
            print(f"[Audio] Loading audio with pydub: {ALARM_SOUND_PATH}")
            audio = AudioSegment.from_file(ALARM_SOUND_PATH)

            _SAMPLE_RATE = audio.frame_rate
            samples = np.array(audio.get_array_of_samples())

            # Shape handling for mono/stereo
            if audio.channels == 2:
                samples = samples.reshape((-1, 2))

            # pydub uses 16-bit samples by default
            _ALERT_DATA = samples.astype(np.float32) / (2 ** 15)

        print(f"[Audio] Loaded OK | SR={_SAMPLE_RATE} | shape={_ALERT_DATA.shape}")

    except Exception as e:
        print(f"[Audio] Failed to load '{ALARM_SOUND_PATH}': {e}")
        _SAMPLE_RATE, _ALERT_DATA = None, None


def play_alert_sound():
    """Play alert sound (non-blocking). Call this inside a Thread."""
    if _ALERT_DATA is None or _SAMPLE_RATE is None:
        print("[Audio] No audio loaded, skipping alert sound.")
        return

    try:
        # Stop any previous playback then play again
        sd.stop()
        sd.play(_ALERT_DATA, _SAMPLE_RATE, blocking=False)
    except Exception as e:
        print(f"[Audio error] {e}")


# ---------------------------
# EAR utils
# ---------------------------
def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))


def eye_aspect_ratio(landmarks, eye_indices, image_w, image_h):
    """
    Compute EAR for one eye given MediaPipe landmarks and indices (6 points).
    landmarks: list of normalized landmarks (x,y,z)
    eye_indices: list of 6 indices (p1..p6)
    image_w, image_h: used to convert normalized coords
    """
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append((lm.x * image_w, lm.y * image_h))

    p1, p2, p3, p4, p5, p6 = pts
    A = euclidean(p2, p6)
    B = euclidean(p3, p5)
    C = euclidean(p1, p4)
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear


# ---------------------------
# Main code
# -------------------------
def main():
    # init audio once at start
    init_audio()

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        face_mesh.close()
        return

    counter = 0
    alarm_on = False
    prev_time = 0

    print("[INFO] Press 'q', 'Q', or 'Esc' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from camera.")
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            ear = None
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(face_landmarks, LEFT_EYE_IDX, w, h)
                right_ear = eye_aspect_ratio(face_landmarks, RIGHT_EYE_IDX, w, h)
                ear = (left_ear + right_ear) / 2.0

                # draw eye landmarks
                for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                    lm = face_landmarks[idx]
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

                # Drowsiness logic
                if ear < EAR_THRESHOLD:
                    counter += 1
                    if counter >= EAR_CONSEC_FRAMES:
                        if not alarm_on:
                            alarm_on = True
                            print("[ALERT] Drowsiness detected!")
                            threading.Thread(
                                target=play_alert_sound,
                                daemon=True
                            ).start()

                        cv2.putText(
                            frame,
                            "DROWSINESS ALERT!!!",
                            (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            (0, 0, 255),
                            3
                        )
                else:
                    counter = 0
                    alarm_on = False

                cv2.putText(
                    frame,
                    f"EAR: {ear:.2f}",
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )
            else:
                counter = 0
                alarm_on = False
                cv2.putText(
                    frame,
                    "Face not detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

            # FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0.0
            prev_time = curr_time
            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (w - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow("MediaPipe Drowsiness Detection", frame)

            # --------- QUIT HANDLING ----------
            # Make sure the OpenCV window has focus when you press the key.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):  # 27 = Esc
                print("[INFO] Quit key pressed, exiting.")
                break

    except KeyboardInterrupt:
        print("[INFO] KeyboardInterrupt, exiting.")
    finally:
        try:
            sd.stop()
        except Exception:
            pass
        try:
            cap.release()
        except Exception:
            pass
        try:
            face_mesh.close()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

if __name__ == "__main__":
    main()
