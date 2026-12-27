# AI Vehicle Speed Detection System

A Python-based computer vision project that detects, tracks, and estimates vehicle speed from **recorded traffic video**.

It uses **YOLO** for vehicle detection, **ByteTrack** for multi-object tracking, and a **two-line calibration method** to calculate speed in **km/h**. The app includes a Streamlit dashboard for manual calibration and live speed visualization.

## Demo

![Demo Frame](assets/demo_frame.jpg)

![Demo GIF](assets/demo.gif)

## Features

- **Recorded video input** (MP4 and other common formats)
- **Vehicle detection** using Ultralytics YOLO
- **Vehicle tracking** using ByteTrack (stable IDs across frames)
- **Live dashboard** built with Streamlit
- **Manual calibration** on the video preview
- **Two-road support** (4 lines total: START/END for Road 1 and Road 2)
- **Independent ROI per road** to avoid cross-road triggering
- **Opposite-direction support** (set A→B direction per road)
- **Live speed display (km/h)** on detected vehicles
- **CSV speed report export** (saved periodically during processing)

## How It Works

1. **Detect vehicles** in each frame (car, motorcycle, bus, truck).
2. **Track vehicles** across frames using ByteTrack.
3. **Calibrate real-world distance** using two lines (START and END) for each road.
4. **Measure time** taken by a vehicle to travel from START (A) to END (B).
5. **Calculate speed**:

   `Speed = Distance / Time` (converted to km/h)

The system also shows a live speed estimate after a vehicle crosses the START line.

## Tech Stack

- **Python**
- **OpenCV** – video/frame processing
- **Ultralytics YOLO** – object detection
- **ByteTrack** – object tracking
- **Streamlit** – dashboard UI
- **NumPy / Pandas** – calculations and CSV reporting

## Project Structure

```text
.
├── app.py                # Streamlit dashboard (calibration + live detection)
├── speed_detector.py     # Detection, tracking, ROI/line logic, speed calculation
├── requirements.txt      # Python dependencies
├── README.md
├── assets/               # Demo screenshot/GIF
└── outputs/              # Generated CSV reports (created at runtime)
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

## Usage

1. Open the Streamlit dashboard in your browser.
2. Select a recorded video (or upload one).
3. Calibrate **Road 1** and **Road 2**:
   - Drag START/END line endpoints on the video preview
   - Adjust each road ROI polygon
   - Set the real-world distance (meters) for each road
4. Turn **Detection ON/OFF** to ON.
5. Click **Start live detection**.
6. View live vehicle IDs and speeds on the video.
7. Download the CSV report from the dashboard (CSV is also saved periodically in `outputs/`).

## Calibration Notes

- Speed accuracy depends heavily on **correct real-world distance** calibration.
- Place START/END lines on a straight road section where vehicles are clearly visible.
- Set A→B according to the **actual travel direction** of each road.
- Keep the camera fixed for better results.
- Use road markings or known site measurements for distance calibration.

## Output

- **Live dashboard preview** with vehicle boxes, IDs, and speed (km/h)
- **CSV report** containing measured speed events

## Limitations

- Accuracy can drop with poor camera angle, occlusion, or incorrect calibration.
- Perspective distortion affects pixel-to-distance estimation (manual calibration is required).
- Performance depends on hardware and selected YOLO model size.

## Future Improvements

- Perspective (homography) calibration for higher accuracy
- Lane-wise analytics and vehicle counting
- Speed violation alerts
- Better automatic calibration using known road markings

## Repository

https://github.com/anshulchikhale30-p/vehicle-speed-detection

