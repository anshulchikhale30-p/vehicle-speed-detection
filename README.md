# Vehicle Speed Detection System (Recorded Video)

This project detects vehicles in a recorded video and shows **live speed detection** using a **two-line calibration method**.

## Features
- Recorded video input (MP4 etc.)
- Vehicle detection with **YOLO** (Ultralytics)
- Multi-object tracking with **ByteTrack**
- Manual calibration through a **Streamlit dashboard**
- **2 roads supported (4 lines total: START/END for Road 1 and Road 2)**
- Opposite road directions supported (set A->B in each road's travel direction)
- **Live playback with real-time detection and speed (km/h) shown on vehicles**
- ON/OFF detection control + Stop button
- Output:
  - CSV speed report (saved periodically)

## Project files
- `app.py` - Streamlit dashboard (calibration + run + downloads)
- `speed_detector.py` - detection/tracking/speed calculation logic
- `requirements.txt` - Python dependencies
- `outputs/` - generated videos and CSV reports (created automatically)

## Setup (Windows / Python)
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the dashboard:

```bash
streamlit run app.py
```

## How to use
1. Open the dashboard in your browser.
2. Select the video (or upload one).
3. Set **Road 1** and **Road 2** START (A) / END (B) lines on the calibration frame.
   - For opposite-direction roads, set A->B according to each road's vehicle direction.
4. Enter the real distance (meters) for each road.
5. Turn **Detection ON/OFF** ON.
6. Click **Start live detection**.
7. Watch live playback with real-time speed shown on vehicles.
8. Click **Stop detection** to stop early (CSV is saved periodically).
9. Download the CSV report.

## Calibration notes (important)
- The two lines on screen are only useful if the **real-world distance** between them is correct.
- Measure the distance using road markings or a known site measurement.
- Place lines on a straight section of road where vehicles pass clearly.
- Use a fixed camera video for better accuracy.
- Make sure vehicles cross **line A first**, then **line B**.

## How speed is calculated
- The system records the frame when a tracked vehicle crosses line A and line B.
- Time = (frame difference) / FPS
- Speed = distance / time (converted to km/h)

## Notes
- On the first run, Ultralytics may download the selected YOLO model weights automatically.
- Accuracy depends mainly on calibration quality, camera angle, and tracking quality.
