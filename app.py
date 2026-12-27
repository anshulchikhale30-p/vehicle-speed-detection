import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from speed_detector import draw_calibration_overlay, get_video_info, process_video_live, read_frame


st.set_page_config(page_title="Vehicle Speed Detection", layout="wide")
st.title("Vehicle Speed Detection System (Live)")
st.caption("Two-road calibration with draggable line endpoints and road ROIs (YOLO + ByteTrack).")

WORKDIR = Path(__file__).parent
OUTPUT_DIR = WORKDIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
STOP_FLAG = OUTPUT_DIR / "STOP.txt"


def list_videos(folder: Path):
    exts = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]


def bgr_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def make_circle(x, y, color, name):
    r = 8
    return {
        "type": "circle",
        "originX": "left",
        "originY": "top",
        "left": int(x - r),
        "top": int(y - r),
        "radius": r,
        "fill": color,
        "stroke": "#ffffff",
        "strokeWidth": 2,
        "opacity": 0.9,
        "name": name,
    }


def make_polygon(points, stroke, fill, name):
    # Fabric polygon points are relative to path offset; easier to use absolute coords via left/top 0
    pts = [{"x": int(x), "y": int(y)} for x, y in points]
    min_x = min(p["x"] for p in pts)
    min_y = min(p["y"] for p in pts)
    return {
        "type": "polygon",
        "version": "4.4.0",
        "originX": "left",
        "originY": "top",
        "left": int(min_x),
        "top": int(min_y),
        "width": int(max(p["x"] for p in pts) - min_x),
        "height": int(max(p["y"] for p in pts) - min_y),
        "fill": fill,
        "stroke": stroke,
        "strokeWidth": 2,
        "opacity": 0.25,
        "name": name,
        "points": pts,
    }


def circle_center(obj):
    # For a circle, left/top are top-left of bounding box
    r = float(obj.get("radius", 8)) * float(obj.get("scaleX", 1))
    left = float(obj.get("left", 0))
    top = float(obj.get("top", 0))
    return (int(left + r), int(top + r))


def polygon_points(obj):
    # st_canvas returns polygon points relative to object; convert to absolute
    pts = obj.get("points", [])
    left = float(obj.get("left", 0))
    top = float(obj.get("top", 0))
    # Fabric stores points relative to the polygon's path offset; using left/top + point - min(point) works for our generated objects.
    if not pts:
        return []
    min_x = min(float(p["x"]) for p in pts)
    min_y = min(float(p["y"]) for p in pts)
    abs_pts = []
    for p in pts:
        x = left + (float(p["x"]) - min_x) * float(obj.get("scaleX", 1))
        y = top + (float(p["y"]) - min_y) * float(obj.get("scaleY", 1))
        abs_pts.append((int(x), int(y)))
    return abs_pts


def point_in_polygon(point, polygon):
    # Ray casting
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return True  # no ROI means don't block
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi)
        if intersects:
            inside = not inside
        j = i
    return inside


def default_zones(w, h):
    # Left carriageway = Road 1, right carriageway = Road 2 (user can drag)
    road1 = {
        "name": "Road 1",
        "line_a": ((int(w * 0.10), int(h * 0.88)), (int(w * 0.48), int(h * 0.88))),
        "line_b": ((int(w * 0.10), int(h * 0.75)), (int(w * 0.48), int(h * 0.75))),
        "distance_m": 10.0,
        "roi": [(int(w*0.02), int(h*0.45)), (int(w*0.50), int(h*0.45)), (int(w*0.50), int(h*0.98)), (int(w*0.02), int(h*0.98))],
    }
    road2 = {
        "name": "Road 2",
        "line_a": ((int(w * 0.52), int(h * 0.55)), (int(w * 0.90), int(h * 0.55))),
        "line_b": ((int(w * 0.52), int(h * 0.72)), (int(w * 0.90), int(h * 0.72))),
        "distance_m": 10.0,
        "roi": [(int(w*0.50), int(h*0.35)), (int(w*0.98), int(h*0.35)), (int(w*0.98), int(h*0.98)), (int(w*0.50), int(h*0.98))],
    }
    return road1, road2


st.sidebar.header("1) Video")
videos = list_videos(WORKDIR)
video_options = ["Use uploaded video"] + [v.name for v in videos]
selected_video_name = st.sidebar.selectbox("Select video", options=video_options, index=1 if len(videos) > 0 else 0)
uploaded = st.sidebar.file_uploader("Or upload a video", type=["mp4", "avi", "mov", "mkv", "m4v"])

source_path = None
if selected_video_name != "Use uploaded video":
    source_path = WORKDIR / selected_video_name
elif uploaded is not None:
    temp_dir = Path(tempfile.gettempdir()) / "vehicle_speed_detection_uploads"
    temp_dir.mkdir(exist_ok=True)
    source_path = temp_dir / uploaded.name
    with open(source_path, "wb") as f:
        f.write(uploaded.getbuffer())

if source_path is None or not Path(source_path).exists():
    st.info("Select a video from the folder or upload one to begin.")
    st.stop()

info = get_video_info(str(source_path))
w, h = int(info["width"]), int(info["height"])
st.sidebar.write(f"**Resolution:** {w} x {h}")
st.sidebar.write(f"**FPS:** {info['fps']:.2f}")
st.sidebar.write(f"**Frames:** {info['total_frames']}")

st.sidebar.header("2) Detection settings")
model_name = st.sidebar.selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
conf = st.sidebar.slider("Confidence", min_value=0.1, max_value=0.9, value=0.30, step=0.05)
iou = st.sidebar.slider("IoU", min_value=0.1, max_value=0.9, value=0.50, step=0.05)
display_every_n = st.sidebar.slider("Preview every N frames", min_value=1, max_value=10, value=1, step=1)

max_frame = max(0, int(info["total_frames"]) - 1)
frame_number = st.sidebar.number_input("Calibration frame", min_value=0, max_value=max_frame, value=min(10, max_frame), step=1)

frame = read_frame(str(source_path), int(frame_number))
frame_rgb = bgr_to_rgb(frame)
pil_bg = Image.fromarray(frame_rgb)

# Session defaults
if "zones_defaults" not in st.session_state or st.session_state.get("zones_size") != (w, h):
    r1, r2 = default_zones(w, h)
    st.session_state["zones_defaults"] = (r1, r2)
    st.session_state["zones_size"] = (w, h)

r1_def, r2_def = st.session_state["zones_defaults"]

st.subheader("Manual calibration (draggable)")
st.write(
    "Drag the colored endpoint circles to set line segments for each road. Drag polygon points to adjust each road ROI. "
    "Road 1 is restricted to left carriageway, Road 2 to right carriageway. Lines should not span both roads."
)

col_cfg1, col_cfg2 = st.columns(2)
with col_cfg1:
    r1_dist = st.number_input("Road 1 distance A->B (meters)", min_value=0.1, max_value=500.0, value=10.0, step=0.5)
with col_cfg2:
    r2_dist = st.number_input("Road 2 distance A->B (meters)", min_value=0.1, max_value=500.0, value=10.0, step=0.5)

# Build initial canvas objects (8 circles + 2 polygons)
initial_objects = [
    make_circle(*r1_def["line_a"][0], "#ff3333", "r1_a_p1"),
    make_circle(*r1_def["line_a"][1], "#ff3333", "r1_a_p2"),
    make_circle(*r1_def["line_b"][0], "#ff9900", "r1_b_p1"),
    make_circle(*r1_def["line_b"][1], "#ff9900", "r1_b_p2"),
    make_circle(*r2_def["line_a"][0], "#00ffff", "r2_a_p1"),
    make_circle(*r2_def["line_a"][1], "#00ffff", "r2_a_p2"),
    make_circle(*r2_def["line_b"][0], "#ff00ff", "r2_b_p1"),
    make_circle(*r2_def["line_b"][1], "#ff00ff", "r2_b_p2"),
    make_polygon(r1_def["roi"], "#00ff00", "rgba(0,255,0,0.15)", "r1_roi"),
    make_polygon(r2_def["roi"], "#0088ff", "rgba(0,136,255,0.15)", "r2_roi"),
]
initial_drawing = {"version": "4.4.0", "objects": initial_objects}

st.markdown(
    "**Legend:** Road 1 START = red points, Road 1 END = orange points, Road 1 ROI = green polygon. "
    "Road 2 START = cyan points, Road 2 END = magenta points, Road 2 ROI = blue polygon. "
    "Use the canvas toolbar **edit/select** toggle to drag points and polygons (editing is available in toolbar)."
)

canvas_result = st_canvas(
    fill_color="rgba(0, 255, 0, 0.15)",
    stroke_width=2,
    stroke_color="#ffffff",
    background_image=pil_bg,
    update_streamlit=True,
    height=h,
    width=w,
    initial_drawing=initial_drawing,
    key=f"canvas_{frame_number}_{w}_{h}",
)

# Parse objects back (fall back to defaults)
zones = None
if canvas_result.json_data and "objects" in canvas_result.json_data:
    objs = canvas_result.json_data["objects"]
    by_name = {o.get("name"): o for o in objs if o.get("name")}
    # Fallback by color if names were not preserved
    by_fill = {}
    for o in objs:
        fill = str(o.get("fill", "")).lower()
        if fill:
            by_fill.setdefault(fill, []).append(o)

    def get_pt(name, default, fallback_fill=None):
        o = by_name.get(name)
        if o and o.get("type") == "circle":
            return circle_center(o)
        if fallback_fill:
            lst = by_fill.get(fallback_fill.lower(), [])
            if lst:
                # pop in order
                o = lst.pop(0)
                if o.get("type") == "circle":
                    return circle_center(o)
        return default

    def get_poly(name, default, fallback_stroke=None):
        o = by_name.get(name)
        if o and o.get("type") in ("polygon", "path"):
            pts = polygon_points(o)
            if len(pts) >= 3:
                return pts
        if fallback_stroke:
            for o2 in objs:
                if str(o2.get("stroke", "")).lower() == fallback_stroke.lower() and o2.get("type") in ("polygon", "path"):
                    pts = polygon_points(o2)
                    if len(pts) >= 3:
                        return pts
        return default

    r1 = {
        "name": "Road 1",
        "line_a": (get_pt("r1_a_p1", r1_def["line_a"][0], "#ff3333"), get_pt("r1_a_p2", r1_def["line_a"][1], "#ff3333")),
        "line_b": (get_pt("r1_b_p1", r1_def["line_b"][0], "#ff9900"), get_pt("r1_b_p2", r1_def["line_b"][1], "#ff9900")),
        "distance_m": float(r1_dist),
        "roi": get_poly("r1_roi", r1_def["roi"], "#00ff00"),
    }
    r2 = {
        "name": "Road 2",
        "line_a": (get_pt("r2_a_p1", r2_def["line_a"][0], "#00ffff"), get_pt("r2_a_p2", r2_def["line_a"][1], "#00ffff")),
        "line_b": (get_pt("r2_b_p1", r2_def["line_b"][0], "#ff00ff"), get_pt("r2_b_p2", r2_def["line_b"][1], "#ff00ff")),
        "distance_m": float(r2_dist),
        "roi": get_poly("r2_roi", r2_def["roi"], "#0088ff"),
    }
    zones = [r1, r2]

if not zones:
    zones = [
        {"name": "Road 1", "line_a": r1_def["line_a"], "line_b": r1_def["line_b"], "distance_m": float(r1_dist), "roi": r1_def["roi"]},
        {"name": "Road 2", "line_a": r2_def["line_a"], "line_b": r2_def["line_b"], "distance_m": float(r2_dist), "roi": r2_def["roi"]},
    ]

# Show parsed overlay for confirmation (ROI shown here for calibration only)
overlay = draw_calibration_overlay(frame, zones, show_roi=True)
st.image(bgr_to_rgb(overlay), caption="Parsed calibration (used for detection)", use_container_width=True)

st.subheader("Live detection controls")
output_name = st.text_input("CSV file name (without .csv)", value="speed_report")
enable_detection = st.checkbox("Detection ON/OFF (ON = live speed detection)", value=True)

col_start, col_stop = st.columns(2)
with col_start:
    start = st.button("Start live detection", type="primary")
with col_stop:
    stop = st.button("Stop detection")

if stop:
    STOP_FLAG.write_text("stop", encoding="utf-8")
    st.warning("Stop signal saved. If detection is running, click again or wait for next check.")

live_frame_placeholder = st.empty()
progress_bar = st.progress(0)
status = st.empty()
metrics_placeholder = st.empty()

if start:
    if not enable_detection:
        st.warning("Detection is OFF. Turn ON the 'Detection ON/OFF' checkbox first.")
        st.stop()

    if STOP_FLAG.exists():
        STOP_FLAG.unlink()

    output_csv_path = OUTPUT_DIR / f"{output_name}.csv"

    try:
        last_result = None
        with st.spinner("Loading model and starting live detection..."):
            updates = process_video_live(
                source_path=str(source_path),
                output_csv_path=str(output_csv_path),
                zones=zones,
                model_name=model_name,
                conf=float(conf),
                iou=float(iou),
                display_every_n=int(display_every_n),
                stop_flag_path=str(STOP_FLAG),
            )

        for update in updates:
            if update["type"] == "progress":
                total = update["total_frames"] or 0
                current = update["frame_index"]
                pct = min(1.0, (current / total)) if total else 0.0
                progress_bar.progress(pct)
                status.write(f"Processing frame {current} / {total or '?'}")
                metrics_placeholder.write(f"Measured speed events (CSV rows): **{update['counted']}**")
            elif update["type"] == "frame":
                frame_rgb_live = bgr_to_rgb(update["frame"])
                live_frame_placeholder.image(frame_rgb_live, caption="Live detection (real-time speed on vehicles)", use_container_width=True)
                metrics_placeholder.write(f"Measured speed events (CSV rows): **{update['counted']}**")
            elif update["type"] == "done":
                last_result = update["result"]

        if last_result:
            progress_bar.progress(1.0)
            msg = f"Processed {last_result['frames_processed']} frames. Measured speed events: {last_result['counted_vehicles']}."
            if last_result.get("stopped"):
                status.warning("Stopped. " + msg)
            else:
                status.success("Done. " + msg)
            st.session_state["last_result"] = last_result
            st.session_state["last_csv"] = str(output_csv_path)

    except Exception as e:
        st.error(f"Processing failed: {e}")

result = st.session_state.get("last_result")
if result:
    st.subheader("Speed report (CSV)")
    records = result.get("records", [])
    if records:
        df = pd.DataFrame(records)
        st.dataframe(df, use_container_width=True)
    else:
        st.warning("No speed measurements recorded yet. Adjust lines/ROI/distance and make sure vehicles cross A then B for their road.")
    csv_path = Path(st.session_state.get("last_csv", OUTPUT_DIR / f"{output_name}.csv"))
    if csv_path.exists():
        with open(csv_path, "rb") as f:
            st.download_button("Download CSV report", data=f.read(), file_name=csv_path.name, mime="text/csv")
        st.info(f"CSV saved in: {csv_path}")
