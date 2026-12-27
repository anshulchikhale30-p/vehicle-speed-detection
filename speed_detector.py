import csv
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


Point = Tuple[int, int]
Line = Tuple[Point, Point]


VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class SpeedRecord:
    track_id: int
    vehicle_type: str
    speed_kmh: float
    road: str
    frame: int
    time_s: float


def _point_side(line: Line, point: Point) -> int:
    (x1, y1), (x2, y2) = line
    px, py = point
    value = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _point_near_segment(line: Line, point: Point, margin: int = 80) -> bool:
    (x1, y1), (x2, y2) = line
    px, py = point
    min_x = min(x1, x2) - margin
    max_x = max(x1, x2) + margin
    min_y = min(y1, y2) - margin
    max_y = max(y1, y2) + margin
    return min_x <= px <= max_x and min_y <= py <= max_y


def _crossed(previous: Optional[int], current: int, line: Line, point: Point) -> bool:
    if previous is None or current == 0 or previous == 0:
        return False
    return previous != current and _point_near_segment(line, point)


def _bbox_reference_point(x1: int, y1: int, x2: int, y2: int) -> Point:
    return (int((x1 + x2) / 2), int(y2))


def _point_in_polygon(point: Point, polygon: List[Point]) -> bool:
    if not polygon or len(polygon) < 3:
        return True
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        denom = (yj - yi) if (yj - yi) != 0 else 1e-9
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / denom + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def _draw_line(frame: np.ndarray, line: Line, label: str, color: Tuple[int, int, int]) -> None:
    cv2.line(frame, line[0], line[1], color, 2)
    cv2.putText(frame, label, (line[0][0] + 5, max(20, line[0][1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def _interpolate_line(line: Line, t: float) -> Point:
    (x1, y1), (x2, y2) = line
    return (int(x1 + (x2 - x1) * t), int(y1 + (y2 - y1) * t))


def _line_mid(line: Line) -> Point:
    return _interpolate_line(line, 0.5)


def draw_calibration_overlay(frame: np.ndarray, zones: List[Dict], show_roi: bool = True) -> np.ndarray:
    overlay = frame.copy()
    for i, zone in enumerate(zones):
        color_a = (0, 0, 255) if i == 0 else (255, 255, 0)
        color_b = (0, 140, 255) if i == 0 else (255, 0, 255)
        _draw_line(overlay, zone["line_a"], f"{zone['name']} START", color_a)
        _draw_line(overlay, zone["line_b"], f"{zone['name']} END", color_b)
        mid_a = _line_mid(zone["line_a"])
        mid_b = _line_mid(zone["line_b"])
        cv2.line(overlay, mid_a, mid_b, (0, 255, 0), 2)
        label_pos = ((mid_a[0] + mid_b[0]) // 2, (mid_a[1] + mid_b[1]) // 2)
        cv2.putText(overlay, f"{zone['name']}: {float(zone['distance_m']):.1f}m", (label_pos[0] + 5, label_pos[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        roi = zone.get("roi", [])
        if show_roi and roi and len(roi) >= 3:
            pts = np.array(roi, dtype=np.int32)
            roi_color = (0, 255, 0) if i == 0 else (255, 136, 0)
            cv2.polylines(overlay, [pts], True, roi_color, 2)
    return overlay


def _save_csv(records: List[SpeedRecord], output_csv_path: str) -> None:
    Path(output_csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=["track_id", "vehicle_type", "speed_kmh", "road", "frame", "time_s"])
        writer_csv.writeheader()
        for r in records:
            writer_csv.writerow({"track_id": r.track_id, "vehicle_type": r.vehicle_type, "speed_kmh": r.speed_kmh,
                                 "road": r.road, "frame": r.frame, "time_s": r.time_s})


def _zone_pixel_distance(zone: Dict) -> float:
    mid_a = _line_mid(zone["line_a"])
    mid_b = _line_mid(zone["line_b"])
    return max(float(np.hypot(mid_b[0] - mid_a[0], mid_b[1] - mid_a[1])), 1.0)


def _zone_for_point(point: Point, zones: List[Dict]) -> Optional[str]:
    # Strict ROI assignment: only trigger if inside that road's ROI
    for z in zones:
        roi = z.get("roi", [])
        if roi and len(roi) >= 3 and _point_in_polygon(point, roi):
            return z["name"]
    return None


def process_video_live(
    source_path: str,
    output_csv_path: str,
    zones: List[Dict],
    model_name: str = "yolov8n.pt",
    conf: float = 0.3,
    iou: float = 0.5,
    display_every_n: int = 1,
    stop_flag_path: Optional[str] = None,
) -> Generator[Dict[str, object], None, None]:
    if not zones:
        raise ValueError("At least one road zone is required.")
    for z in zones:
        if float(z["distance_m"]) <= 0:
            raise ValueError(f"Distance must be > 0 for {z.get('name', 'zone')}.")

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {source_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    model = YOLO(model_name)

    prev_sides = {z["name"]: defaultdict(lambda: {"A": None, "B": None}) for z in zones}
    line_times = {z["name"]: defaultdict(lambda: {"A": None, "B": None}) for z in zones}
    counted_ids = {z["name"]: set() for z in zones}
    zone_m_per_px = {z["name"]: float(z["distance_m"]) / _zone_pixel_distance(z) for z in zones}

    track_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=8))
    live_speed: Dict[int, float] = {}
    track_zone: Dict[int, str] = {}
    records: List[SpeedRecord] = []
    last_csv_save_frame = 0
    frame_index = 0
    stopped = False

    try:
        while True:
            if stop_flag_path and Path(stop_flag_path).exists():
                stopped = True
                break

            ret, frame = cap.read()
            if not ret:
                break
            frame_index += 1

            results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, iou=iou,
                                  classes=list(VEHICLE_CLASSES.keys()), verbose=False)
            annotated = frame.copy()
            # Draw lines only (ROI used for logic, not shown as box)
            annotated = draw_calibration_overlay(annotated, zones, show_roi=False)

            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int)
                clss = boxes.cls.cpu().numpy().astype(int)

                for (x1, y1, x2, y2), track_id, cls_id in zip(xyxy, ids, clss):
                    x1i, y1i, x2i, y2i = map(int, [x1, y1, x2, y2])
                    point = _bbox_reference_point(x1i, y1i, x2i, y2i)
                    vehicle_type = VEHICLE_CLASSES.get(int(cls_id), str(int(cls_id)))
                    track_history[track_id].append((frame_index, point[0], point[1]))

                    # Assign zone strictly by ROI containment
                    current_zone = _zone_for_point(point, zones)
                    if current_zone is not None:
                        track_zone[track_id] = current_zone
                    zname = track_zone.get(track_id)  # may be None if never inside any ROI

                    # Only process and display vehicles inside a road ROI
                    if zname is None or current_zone != zname:
                        continue

                    zone = next(z for z in zones if z["name"] == zname)
                    side_a = _point_side(zone["line_a"], point)
                    side_b = _point_side(zone["line_b"], point)

                    if _crossed(prev_sides[zname][track_id]["A"], side_a, zone["line_a"], point):
                        if line_times[zname][track_id]["A"] is None:
                            line_times[zname][track_id]["A"] = frame_index
                    if _crossed(prev_sides[zname][track_id]["B"], side_b, zone["line_b"], point):
                        if line_times[zname][track_id]["B"] is None and line_times[zname][track_id]["A"] is not None:
                            line_times[zname][track_id]["B"] = frame_index

                    prev_sides[zname][track_id]["A"] = side_a
                    prev_sides[zname][track_id]["B"] = side_b

                    t_a = line_times[zname][track_id]["A"]
                    t_b = line_times[zname][track_id]["B"]
                    if t_a is not None and t_b is not None and t_b > t_a and track_id not in counted_ids[zname]:
                        time_s = (t_b - t_a) / fps
                        if time_s > 0:
                            speed_kmh = (float(zone["distance_m"]) / time_s) * 3.6
                            live_speed[track_id] = speed_kmh
                            counted_ids[zname].add(track_id)
                            records.append(SpeedRecord(
                                track_id=int(track_id), vehicle_type=vehicle_type, speed_kmh=round(speed_kmh, 2),
                                road=zname, frame=int(frame_index), time_s=round(frame_index / fps, 3),
                            ))

                    # Live instantaneous estimate only after START line is crossed
                    started = line_times[zname][track_id]["A"] is not None
                    hist = track_history[track_id]
                    if started and len(hist) >= 2 and track_id not in counted_ids[zname]:
                        f0, x0p, y0p = hist[0]
                        f1, x1p, y1p = hist[-1]
                        dt_frames = f1 - f0
                        if dt_frames > 0:
                            pixel_dist = float(np.hypot(x1p - x0p, y1p - y0p))
                            meters = pixel_dist * zone_m_per_px[zname]
                            speed_kmh_est = (meters / (dt_frames / fps)) * 3.6
                            if 0 <= speed_kmh_est < 200:
                                prev = live_speed.get(track_id)
                                live_speed[track_id] = speed_kmh_est if prev is None else (0.7 * prev + 0.3 * speed_kmh_est)

                    label = f"ID {track_id} {vehicle_type} [{zname}]"
                    if started and track_id in live_speed:
                        label += f" {live_speed[track_id]:.1f} km/h"
                    elif started:
                        label += " -- km/h"
                    else:
                        label += ""

                    cv2.rectangle(annotated, (x1i, y1i), (x2i, y2i), (0, 200, 0), 2)
                    cv2.circle(annotated, point, 4, (0, 0, 255), -1)
                    cv2.putText(annotated, label, (x1i, max(20, y1i - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2, cv2.LINE_AA)

            cv2.putText(annotated, f"Frame: {frame_index}/{total_frames or '?'}  Measured: {len(records)}  (Live preview)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

            if frame_index - last_csv_save_frame >= 30:
                _save_csv(records, output_csv_path)
                last_csv_save_frame = frame_index

            if frame_index % 10 == 0 or frame_index == total_frames:
                yield {"type": "progress", "frame_index": frame_index, "total_frames": total_frames, "counted": len(records)}

            if display_every_n and (frame_index % display_every_n == 0 or frame_index == 1):
                display_frame = annotated
                max_w = 960
                if width > max_w:
                    scale = max_w / width
                    display_frame = cv2.resize(annotated, (int(width * scale), int(height * scale)))
                yield {"type": "frame", "frame": display_frame, "frame_index": frame_index, "total_frames": total_frames, "counted": len(records)}
    finally:
        cap.release()

    _save_csv(records, output_csv_path)
    yield {"type": "done", "result": {
        "frames_processed": frame_index, "fps": fps, "counted_vehicles": len(records),
        "output_csv_path": output_csv_path, "records": [r.__dict__ for r in records], "stopped": stopped,
    }}


def get_video_info(video_path: str) -> Dict[str, object]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return {"fps": fps, "width": width, "height": height, "total_frames": total_frames, "duration_s": (total_frames / fps) if fps else 0}


def read_frame(video_path: str, frame_number: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError("Could not read the selected frame from the video.")
    return frame
