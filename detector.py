import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from scipy.spatial import distance as dist
import winsound
import time
import threading
import subprocess 
import random
import csv
import os
from datetime import datetime

# --- Configuration & Thresholds ---
EAR_THRESHOLD = 0.22        # Eye Aspect Ratio (Drowsiness)
MAR_THRESHOLD = 0.40        # Mouth Aspect Ratio (Yawning)
POSE_SIDE_THRESHOLD = 0.25  # Head turn tolerance
POSE_UP_DOWN_THRESHOLD = 0.20 # Head nod tolerance
FATIGUE_BLINK_DURATION = 0.60 
CONSECUTIVE_FRAMES = 20     
YAWN_GRACE_FRAMES = 30      # Frames to suppress alerts after a yawn

# Landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [61, 291, 13, 14, 312, 317, 82, 87]
NOSE_TIP = 1
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

# --- Logging Setup ---
LOG_FILE = "session_logs.csv"

def log_event(event_type, details):
    """Logs safety events to a CSV file"""
    file_exists = os.path.isfile(LOG_FILE)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        with open(LOG_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Event Type", "Details"])
            writer.writerow([timestamp, event_type, details])
    except Exception as e:
        print(f"Logging Error: {e}")

def speak_powershell(text):
    """Uses native Windows TTS via PowerShell with varied messages"""
    try:
        msg = text if isinstance(text, str) else random.choice(text)
        def _run():
            cmd = f"Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{msg}')"
            subprocess.run(["powershell", "-NoProfile", "-Command", cmd], creationflags=subprocess.CREATE_NO_WINDOW)
        threading.Thread(target=_run, daemon=True).start()
    except:
        pass

def calculate_ear(eye_landmarks, landmarks):
    p = [landmarks[i] for i in eye_landmarks]
    v1 = dist.euclidean(p[1], p[5])
    v2 = dist.euclidean(p[2], p[4])
    h = dist.euclidean(p[0], p[3])
    return (v1 + v2) / (2.0 * h)

def calculate_mar(mouth_landmarks, landmarks):
    p = [landmarks[i] for i in mouth_landmarks]
    h = dist.euclidean(p[0], p[1])
    v1 = dist.euclidean(p[2], p[3])
    v2 = dist.euclidean(p[4], p[5])
    v3 = dist.euclidean(p[6], p[7])
    return (v1 + v2 + v3) / (3.0 * h)

def get_pose_ratios(landmarks):
    nose = np.array(landmarks[NOSE_TIP])
    l_cheek = np.array(landmarks[LEFT_CHEEK])
    r_cheek = np.array(landmarks[RIGHT_CHEEK])
    
    face_width = dist.euclidean(l_cheek, r_cheek)
    if face_width == 0: return 0, 0
    
    d_left = dist.euclidean(nose, l_cheek)
    horizontal_ratio = (d_left / face_width) - 0.5
    
    l_eye_center = np.mean([landmarks[i] for i in LEFT_EYE], axis=0)
    r_eye_center = np.mean([landmarks[i] for i in RIGHT_EYE], axis=0)
    eye_mid = (l_eye_center + r_eye_center) / 2
    mouth_mid = np.mean([landmarks[i] for i in MOUTH], axis=0)
    
    face_height = dist.euclidean(eye_mid, mouth_mid)
    nose_up = dist.euclidean(nose, eye_mid)
    vertical_ratio = nose_up / face_height
    
    return horizontal_ratio, vertical_ratio

def main():
    base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options, running_mode=vision.RunningMode.VIDEO, num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    
    cap = cv2.VideoCapture(0)
    
    # Counters
    counters = {'drowsy': 0, 'yawn': 0, 'distracted': 0, 'yawn_grace': 0}
    
    # Timers
    last_beep_time = 0
    last_voice_time = 0
    last_log_time = 0 # Prevent log spam
    
    # Blink State
    is_blinking = False
    blink_start = 0
    blink_count = 0
    
    # Calibration
    calibrating = True
    calib_frames = 0
    baseline_h = 0.0
    baseline_v = 0.0
    
    print("System Starting... Using Native Windows TTS.")
    speak_powershell("System initializing. Please look at the camera.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        now_ms = int(time.time() * 1000)
        results = detector.detect_for_video(mp_img, now_ms)
        now = time.time()

        if results.face_landmarks:
            h, w, _ = frame.shape
            landmarks = [(lm.x * w, lm.y * h) for lm in results.face_landmarks[0]]
            
            # --- Metrics ---
            ear = (calculate_ear(LEFT_EYE, landmarks) + calculate_ear(RIGHT_EYE, landmarks)) / 2.0
            mar = calculate_mar(MOUTH, landmarks)
            curr_h, curr_v = get_pose_ratios(landmarks)
            
            # --- Calibration ---
            if calibrating:
                baseline_h += curr_h
                baseline_v += curr_v
                calib_frames += 1
                
                cv2.putText(frame, f"CALIBRATING... {int((calib_frames/60)*100)}%", (50, h//2), 0, 1, (255, 255, 0), 2)
                
                if calib_frames >= 60:
                    baseline_h /= 60
                    baseline_v /= 60
                    calibrating = False
                    speak_powershell("Calibration complete. System active.")
            else:
                # --- Relative Pose ---
                diff_h = curr_h - baseline_h
                diff_v = curr_v - baseline_v
                
                # --- Alert Logic ---
                alert_queue = []
                voice_text = ""
                
                is_active_yawn = mar > MAR_THRESHOLD
                if is_active_yawn:
                    counters['yawn_grace'] = YAWN_GRACE_FRAMES
                
                # Suppress alerts if currently yawning OR in grace period
                is_suppressed = is_active_yawn or counters['yawn_grace'] > 0
                
                if counters['yawn_grace'] > 0:
                    counters['yawn_grace'] -= 1
                
                # 1. Drowsiness (High Priority)
                if ear < EAR_THRESHOLD and not is_suppressed:
                    counters['drowsy'] += 1
                    if counters['drowsy'] > CONSECUTIVE_FRAMES:
                        alert_queue.append("DROWSY")
                        if not voice_text: 
                            voice_text = ["Wake up!", "Eyes on the road!", "Stay alert!"]
                else: counters['drowsy'] = 0
                
                # 2. Fatigue (Long Blink)

                
                # 3. Yawning
                if is_active_yawn:
                    counters['yawn'] += 1
                    if counters['yawn'] > CONSECUTIVE_FRAMES:
                        alert_queue.append("YAWN")
                        if not voice_text: 
                            voice_text = ["Take a break.", "You are yawning.", "Fresh air needed."]
                else: counters['yawn'] = 0
                
                # 4. Distraction
                is_looking_away = abs(diff_h) > POSE_SIDE_THRESHOLD or abs(diff_v) > POSE_UP_DOWN_THRESHOLD
                
                if is_looking_away and not is_suppressed:
                    counters['distracted'] += 1
                    if counters['distracted'] > CONSECUTIVE_FRAMES:
                        alert_queue.append("DISTRACTION")
                        if not voice_text: 
                            voice_text = ["Look straight.", "Focus on driving.", "Eyes forward."]
                else: counters['distracted'] = 0
                
                # --- Display ---
                cv2.putText(frame, f"EAR: {ear:.2f} MAR: {mar:.2f}", (20, 30), 0, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"H-Diff: {diff_h:.2f} V-Diff: {diff_v:.2f}", (20, 60), 0, 0.6, (0, 255, 0), 2)
                
                # Alerts & Logging
                if alert_queue:
                    # Visual
                    y_pos = 150
                    for al in alert_queue:
                        cv2.putText(frame, al + "!", (w//2-70, y_pos), 0, 1.5, (0, 0, 255), 4)
                        y_pos += 50
                    
                    # Beep
                    if (now - last_beep_time > 0.5):
                        threading.Thread(target=lambda: winsound.Beep(2000, 150), daemon=True).start()
                        last_beep_time = now
                    
                    # Voice
                    if (now - last_voice_time > 4.0):
                        speak_powershell(voice_text)
                        last_voice_time = now
                    
                    # Log (Throttle to 1 log per 2 seconds to avoid huge files)
                    if (now - last_log_time > 2.0):
                        details = f"EAR:{ear:.2f}|MAR:{mar:.2f}|H:{diff_h:.2f}|V:{diff_v:.2f}"
                        log_event(alert_queue[0], details)
                        last_log_time = now

        cv2.imshow('DDD - Analytics Enabled', frame)
        if cv2.waitKey(5) & 0xFF == ord('q'): break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
