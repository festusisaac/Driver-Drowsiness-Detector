# Drowsiness Detection System

This system uses computer vision to detect if a driver is falling asleep by monitoring the Eye Aspect Ratio (EAR).

## Features
- **Drowsiness Detection**: Real-time eye monitoring using EAR.
- **Yawning Detection**: Monitors MAR (Mouth Aspect Ratio) for excessive yawning.
- **Head Pose Estimation**: Detects distraction by monitoring head rotation (Pitch and Yaw).
- **Audio/Visual Alerts**: System beeps and on-screen warnings for all safety triggers.

## Requirements
- Python 3.7+
- OpenCV (`cv2`)
- Mediapipe
- Numpy
- Scipy
- `face_landmarker.task` (downloaded automatically by the script or provided in folder)

## How to use
1. Run the script:
   ```bash
   python detector.py
   ```
2. A window will open showing your webcam feed.
3. Close your eyes for a few seconds to trigger the alarm.
4. Press 'q' to quit the application.

## How it works
The Eye Aspect Ratio (EAR) is calculated based on the distance between eye landmarks. When the eyes are open, EAR is relatively constant. When the eyes close, EAR drops significantly. If it stays below a threshold (0.2) for a sufficient number of frames, the system triggers an alert.
