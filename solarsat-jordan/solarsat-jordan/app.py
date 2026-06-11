import os
import time
import queue
import threading
import shutil
import io
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, send_from_directory, jsonify, send_file

try:
    cv2.setNumThreads(1)
except Exception:
    pass

try:
    import tensorflow as tf
except Exception:
    tf = None

try:
    from openpyxl import Workbook, load_workbook
    from openpyxl.chart import LineChart, BarChart, Reference
    from openpyxl.chart.label import DataLabelList
    from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
    from openpyxl.utils import get_column_letter
except Exception:
    Workbook = None
    load_workbook = None
    LineChart = None
    BarChart = None
    Reference = None
    DataLabelList = None

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")

IMG_SIZE = (224, 224)
TARGET_SIZE = (760, 300)  # website video box size

# Performance settings
PROCESS_WIDTH = 360
PROCESS_HEIGHT = 270
STREAM_FPS = 12
PREDICT_EVERY_SECONDS = 0.35
JPEG_QUALITY = 62

LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
EXCEL_PATH = LOG_DIR / "solar_analysis_log.xlsx"
DOWNLOAD_DIR = LOG_DIR / "downloads"
DOWNLOAD_DIR.mkdir(exist_ok=True)
DETAIL_SAMPLE_SECONDS = 1
AVERAGE_INTERVAL_SECONDS = 120

excel_lock = threading.Lock()
excel_queue = queue.Queue(maxsize=200)
last_detail_log_time = 0.0
last_average_log_time = time.time()
window_samples = []
total_frames_analyzed = 0
excel_detail_rows = 0
excel_average_rows = 0

worker_started = False
worker_lock = threading.Lock()
latest_jpeg = None
latest_jpeg_lock = threading.Lock()
last_prediction = {"label": "Starting", "confidence": 0.0}
last_prediction_time = 0.0

latest_metrics = {
    "suitable_area": 0,
    "medium_area": 0,
    "not_suitable": 0,
    "sunlight_exposure": 0,
    "obstacle_detection": "Active",
    "ai_classification": "Live",
    "label": "Starting",
    "confidence": 0,
    "solar_score": 0,
    "bright_area": 0,
    "shadow_coverage": 0,
    "brightness": 0,
    "recommendation": "Starting",
    "reason": "Waiting for camera frames",
    "total_frames_analyzed": 0,
    "excel_file": "logs/solar_analysis_log.xlsx",
    "excel_detail_rows": 0,
    "excel_average_rows": 0,
    "next_average_in_seconds": AVERAGE_INTERVAL_SECONDS,
}


def find_file(filename):
    candidates = [
        BASE_DIR / filename,
        BASE_DIR.parent / filename,
        BASE_DIR.parent.parent / filename,
        Path.cwd() / filename,
        Path.cwd().parent / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_ai_model():
    if tf is None:
        print("TensorFlow not available. Running brightness fallback only.")
        return None, ["low", "suitable"]

    model_path = find_file("solar_model.h5")
    class_path = find_file("class_names.txt")

    if model_path is None or class_path is None:
        print("solar_model.h5 or class_names.txt not found. Running brightness fallback only.")
        return None, ["low", "suitable"]

    print("Loading model:", model_path)
    model = tf.keras.models.load_model(str(model_path))

    with open(class_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f.readlines() if line.strip()]

    print("Classes:", class_names)
    return model, class_names


model, class_names = load_ai_model()


def init_excel_file():
    if Workbook is None:
        print("openpyxl is not installed. Excel logging disabled.")
        return

    if EXCEL_PATH.exists():
        return

    wb = Workbook()
    ws_details = wb.active
    ws_details.title = "Live Details"
    ws_avg = wb.create_sheet("2-Minute Averages")
    ws_summary = wb.create_sheet("Summary")
    ws_charts = wb.create_sheet("Charts")

    details_headers = [
        "Timestamp", "Label", "Confidence %", "Solar Score %", "Suitable Area %",
        "Medium Area %", "Not Suitable %", "Sunlight Exposure %", "Bright Area %",
        "Shadow Coverage %", "Brightness", "Recommendation", "Reason",
        "Total Frames Analyzed"
    ]
    avg_headers = [
        "Window Start", "Window End", "Samples", "Dominant Label", "Avg Confidence %",
        "Avg Solar Score %", "Avg Suitable Area %", "Avg Medium Area %", "Avg Not Suitable %",
        "Avg Sunlight Exposure %", "Avg Bright Area %", "Avg Shadow Coverage %",
        "Avg Brightness", "Recommendation"
    ]
    summary_rows = [
        ["SolarSat Jordan - AI Live Analysis Log"],
        ["File purpose", "Stores live camera AI details and 2-minute averages."],
        ["Live Details", "One row is recorded every second while the camera is running."],
        ["2-Minute Averages", "One average row is recorded every 2 minutes. Downloads also include the current partial average."],
        ["Charts", "Auto-updated line and bar charts are created from the 2-minute average rows."],
        ["Performance note", "Excel writes run in a background thread to keep the live video smooth."],
        ["Generated by", "SolarSat Python Flask live system"],
    ]

    ws_details.append(details_headers)
    ws_avg.append(avg_headers)
    for row in summary_rows:
        ws_summary.append(row)

    style_workbook(wb)
    wb.save(EXCEL_PATH)


def style_workbook(wb):
    header_fill = PatternFill("solid", fgColor="E87535")
    title_fill = PatternFill("solid", fgColor="1F1F1F")
    white_font = Font(color="FFFFFF", bold=True)
    title_font = Font(color="FFFFFF", bold=True, size=14)
    thin = Side(style="thin", color="444444")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for row in ws.iter_rows():
            for cell in row:
                cell.border = border
                cell.alignment = Alignment(vertical="center", wrap_text=True)
        if ws.max_row >= 1:
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = white_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        if ws.title == "Summary":
            ws[1][0].fill = title_fill
            ws[1][0].font = title_font
        for col_idx in range(1, ws.max_column + 1):
            col_letter = get_column_letter(col_idx)
            max_len = 12
            for cell in ws[col_letter]:
                if cell.value is not None:
                    max_len = max(max_len, min(len(str(cell.value)) + 2, 36))
            ws.column_dimensions[col_letter].width = max_len


def build_excel_charts(wb):
    """Create/update Excel charts from the 2-minute average sheet."""
    if LineChart is None or BarChart is None or Reference is None:
        return

    if "2-Minute Averages" not in wb.sheetnames:
        return

    ws_avg = wb["2-Minute Averages"]
    if "Charts" in wb.sheetnames:
        ws_charts = wb["Charts"]
        ws_charts._charts = []
        ws_charts.delete_rows(1, ws_charts.max_row)
    else:
        ws_charts = wb.create_sheet("Charts")

    ws_charts.sheet_view.showGridLines = False
    ws_charts["A1"] = "SolarSat Jordan - 2-Minute Average Analytics"
    ws_charts["A1"].font = Font(bold=True, size=16, color="FFFFFF")
    ws_charts["A1"].fill = PatternFill("solid", fgColor="1F1F1F")
    ws_charts.merge_cells("A1:H1")

    if ws_avg.max_row < 2:
        ws_charts["A3"] = "Charts will appear after the first 2-minute average is recorded."
        ws_charts["A3"].font = Font(italic=True, color="666666")
        ws_charts.column_dimensions["A"].width = 60
        return

    # Line chart: Solar Score trend every two minutes
    line = LineChart()
    line.title = "Solar Score Trend (2-Minute Averages)"
    line.y_axis.title = "Average solar score (%)"
    line.x_axis.title = "Window end time"
    line.height = 8
    line.width = 18
    data = Reference(ws_avg, min_col=6, min_row=1, max_row=ws_avg.max_row)  # Avg Solar Score %
    cats = Reference(ws_avg, min_col=2, min_row=2, max_row=ws_avg.max_row)  # Window End
    line.add_data(data, titles_from_data=True)
    line.set_categories(cats)
    line.legend = None
    ws_charts.add_chart(line, "A3")

    # Bar chart: latest 2-minute average metrics
    latest = ws_avg.max_row
    chart_table_start = 22
    ws_charts[f"A{chart_table_start}"] = "Latest 2-Minute Average Metrics"
    ws_charts[f"A{chart_table_start}"].font = Font(bold=True, size=13)
    metric_rows = [
        ("Suitable Area %", ws_avg.cell(latest, 7).value),
        ("Medium Area %", ws_avg.cell(latest, 8).value),
        ("Not Suitable %", ws_avg.cell(latest, 9).value),
        ("Sunlight Exposure %", ws_avg.cell(latest, 10).value),
        ("Bright Area %", ws_avg.cell(latest, 11).value),
        ("Shadow Coverage %", ws_avg.cell(latest, 12).value),
    ]
    ws_charts[f"A{chart_table_start+1}"] = "Metric"
    ws_charts[f"B{chart_table_start+1}"] = "Value"
    for i, (name, value) in enumerate(metric_rows, start=chart_table_start + 2):
        ws_charts[f"A{i}"] = name
        ws_charts[f"B{i}"] = value

    bar = BarChart()
    bar.title = "Latest Average Solar Analysis Breakdown"
    bar.y_axis.title = "Percentage (%)"
    bar.x_axis.title = "Metric"
    bar.height = 8
    bar.width = 18
    data = Reference(ws_charts, min_col=2, min_row=chart_table_start+1, max_row=chart_table_start+1+len(metric_rows))
    cats = Reference(ws_charts, min_col=1, min_row=chart_table_start+2, max_row=chart_table_start+1+len(metric_rows))
    bar.add_data(data, titles_from_data=True)
    bar.set_categories(cats)
    bar.legend = None
    try:
        bar.dataLabels = DataLabelList()
        bar.dataLabels.showVal = True
    except Exception:
        pass
    ws_charts.add_chart(bar, "J3")

    # Small summary cells
    ws_charts["J22"] = "Latest recommendation"
    ws_charts["K22"] = ws_avg.cell(latest, 14).value
    ws_charts["J23"] = "Dominant label"
    ws_charts["K23"] = ws_avg.cell(latest, 4).value
    ws_charts["J24"] = "Samples in window"
    ws_charts["K24"] = ws_avg.cell(latest, 3).value

    for col in range(1, 12):
        ws_charts.column_dimensions[get_column_letter(col)].width = 18



def flush_excel_queue_now(include_current_partial=True):
    """Write all pending detail/average rows to the workbook before downloading.
    Also adds a current partial-average row when at least one sample exists, so the Excel
    file always contains the latest analysis state even if 2 minutes have not passed yet.
    """
    global excel_detail_rows, excel_average_rows, window_samples
    if Workbook is None or load_workbook is None:
        return

    detail_rows = []
    avg_rows = []

    while True:
        try:
            item = excel_queue.get_nowait()
        except queue.Empty:
            break
        if item is None:
            continue
        kind, row = item
        if kind == "detail":
            detail_rows.append(row)
        elif kind == "avg":
            avg_rows.append(row)

    # Add the current unfinished 2-minute window as a clearly marked partial average.
    # This does not clear the live window; the official 2-minute row will still be written on time.
    partial_row = None
    if include_current_partial and window_samples:
        partial_row = average_samples(window_samples)
        if partial_row is not None:
            partial_row[13] = str(partial_row[13]) + " (Current partial average)"

    if not detail_rows and not avg_rows and partial_row is None:
        return

    with excel_lock:
        init_excel_file()
        wb = load_workbook(EXCEL_PATH)
        ws_details = wb["Live Details"]
        ws_avg = wb["2-Minute Averages"]

        for row in detail_rows:
            ws_details.append(row)
        for row in avg_rows:
            ws_avg.append(row)
        if partial_row is not None:
            ws_avg.append(partial_row)

        excel_detail_rows += len(detail_rows)
        excel_average_rows += len(avg_rows) + (1 if partial_row is not None else 0)

        try:
            build_excel_charts(wb)
            style_workbook(wb)
        except Exception as exc:
            print("Excel flush chart/style warning:", exc)
        wb.save(EXCEL_PATH)

    latest_metrics["excel_detail_rows"] = excel_detail_rows
    latest_metrics["excel_average_rows"] = excel_average_rows

def finalize_excel_for_download():
    """Return a BytesIO Excel file so browser downloads stay stable and do not depend on a locked file path."""
    init_excel_file()
    # Ensure the downloaded workbook contains all saved live rows and the latest partial average.
    flush_excel_queue_now(include_current_partial=True)

    output = io.BytesIO()

    if load_workbook is None or Workbook is None:
        # Emergency fallback workbook if openpyxl is unavailable after startup.
        wb = Workbook()
        ws = wb.active
        ws.title = "SolarSat Log"
        ws.append(["Status", "Excel logging library is not available."])
        wb.save(output)
        output.seek(0)
        return output

    with excel_lock:
        try:
            wb = load_workbook(EXCEL_PATH)
        except Exception:
            # If the workbook is corrupted or temporarily unavailable, recreate a clean one.
            if EXCEL_PATH.exists():
                backup = EXCEL_PATH.with_suffix(f".backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
                try:
                    shutil.copy2(EXCEL_PATH, backup)
                except Exception:
                    pass
            try:
                EXCEL_PATH.unlink(missing_ok=True)
            except Exception:
                pass
            init_excel_file()
            wb = load_workbook(EXCEL_PATH)

        # Charts are helpful but should never break the download.
        try:
            build_excel_charts(wb)
            style_workbook(wb)
        except Exception as exc:
            print("Excel chart/style warning:", exc)

        wb.save(output)

    output.seek(0)
    return output


def excel_writer_worker():
    global excel_detail_rows, excel_average_rows
    if Workbook is None or load_workbook is None:
        return

    init_excel_file()

    while True:
        detail_rows = []
        avg_rows = []

        try:
            item = excel_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if item is None:
            break

        kind, row = item
        if kind == "detail":
            detail_rows.append(row)
        elif kind == "avg":
            avg_rows.append(row)

        # Batch pending rows so Excel does not slow the video stream.
        while True:
            try:
                kind, row = excel_queue.get_nowait()
                if kind == "detail":
                    detail_rows.append(row)
                elif kind == "avg":
                    avg_rows.append(row)
            except queue.Empty:
                break

        with excel_lock:
            wb = load_workbook(EXCEL_PATH)
            ws_details = wb["Live Details"]
            ws_avg = wb["2-Minute Averages"]
            for row in detail_rows:
                ws_details.append(row)
            for row in avg_rows:
                ws_avg.append(row)
            excel_detail_rows += len(detail_rows)
            excel_average_rows += len(avg_rows)
            # Update Excel charts whenever a new 2-minute average is recorded.
            if avg_rows:
                build_excel_charts(wb)
            style_workbook(wb)
            wb.save(EXCEL_PATH)

        latest_metrics["excel_detail_rows"] = excel_detail_rows
        latest_metrics["excel_average_rows"] = excel_average_rows


def average_samples(samples):
    if not samples:
        return None

    labels = [s["label"] for s in samples]
    dominant_label = max(set(labels), key=labels.count)

    def avg(key):
        return round(sum(float(s[key]) for s in samples) / len(samples), 1)

    avg_score = avg("solar_score")
    if avg_score >= 75:
        recommendation = "Recommended for Solar Panels"
    elif avg_score >= 45:
        recommendation = "Needs More Analysis"
    else:
        recommendation = "Not Recommended"

    return [
        samples[0]["timestamp"],
        samples[-1]["timestamp"],
        len(samples),
        dominant_label,
        avg("confidence"),
        avg("solar_score"),
        avg("suitable_area"),
        avg("medium_area"),
        avg("not_suitable"),
        avg("sunlight_exposure"),
        avg("bright_area"),
        avg("shadow_coverage"),
        avg("brightness"),
        recommendation,
    ]


def maybe_log_to_excel(metrics):
    global last_detail_log_time, last_average_log_time, window_samples, latest_metrics
    now = time.time()
    latest_metrics["next_average_in_seconds"] = max(0, int(AVERAGE_INTERVAL_SECONDS - (now - last_average_log_time)))

    if now - last_detail_log_time < DETAIL_SAMPLE_SECONDS:
        return

    last_detail_log_time = now
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sample = dict(metrics)
    sample["timestamp"] = timestamp
    window_samples.append(sample)

    detail_row = [
        timestamp,
        metrics["label"],
        metrics["confidence"],
        metrics["solar_score"],
        metrics["suitable_area"],
        metrics["medium_area"],
        metrics["not_suitable"],
        metrics["sunlight_exposure"],
        metrics["bright_area"],
        metrics["shadow_coverage"],
        metrics["brightness"],
        metrics["recommendation"],
        metrics["reason"],
        metrics["total_frames_analyzed"],
    ]

    try:
        excel_queue.put_nowait(("detail", detail_row))
    except queue.Full:
        pass

    if now - last_average_log_time >= AVERAGE_INTERVAL_SECONDS:
        avg_row = average_samples(window_samples)
        window_samples = []
        last_average_log_time = now
        if avg_row is not None:
            try:
                excel_queue.put_nowait(("avg", avg_row))
            except queue.Full:
                pass


def get_color(label):
    if label == "suitable":
        return (0, 255, 0)
    elif label == "medium":
        return (0, 255, 255)
    else:
        return (0, 0, 255)


def predict_frame(frame):
    global last_prediction, last_prediction_time
    now = time.time()

    # Reuse the last prediction for a few frames to reduce delay.
    if now - last_prediction_time < PREDICT_EVERY_SECONDS:
        return last_prediction["label"], last_prediction["confidence"]

    if model is not None:
        img = cv2.resize(frame, IMG_SIZE)
        img = img.astype("float32")
        img = np.expand_dims(img, axis=0)
        preds = model.predict(img, verbose=0)
        idx = int(np.argmax(preds[0]))
        label = class_names[idx]
        confidence = float(preds[0][idx]) * 100
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        label = "suitable" if brightness >= 110 else "low"
        confidence = min(99.0, max(55.0, abs(brightness - 110) * 0.9 + 55))

    last_prediction = {"label": label, "confidence": confidence}
    last_prediction_time = now
    return label, confidence


def get_decision(label, confidence, gray):
    brightness = float(np.mean(gray))
    shadow_mask = gray < 65
    shadow_percent = float(np.sum(shadow_mask) / gray.size * 100)
    bright_percent = float(np.sum(gray > 180) / gray.size * 100)

    if label == "suitable":
        solar_score = min(100, 75 + confidence * 0.25)
        recommendation = "Recommended for Solar Panels"
        reason = "High light level and low shadow coverage"
    elif label == "medium":
        solar_score = min(74, 45 + confidence * 0.25)
        recommendation = "Needs More Analysis"
        reason = "Moderate light or partial shadow detected"
    else:
        solar_score = max(0, 40 - shadow_percent * 0.3)
        recommendation = "Not Recommended"
        reason = "Low light or high shadow coverage detected"

    return solar_score, recommendation, reason, brightness, shadow_percent, bright_percent, shadow_mask


def add_shadow_overlay(frame, shadow_mask):
    overlay = frame.copy()
    overlay[shadow_mask] = (0, 0, 255)
    return cv2.addWeighted(frame, 0.75, overlay, 0.25, 0)


def add_text(view, title, label, confidence, color):
    cv2.putText(view, title, (25, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
    cv2.putText(view, label, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
    cv2.putText(view, f"{confidence:.1f}%", (14, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
    return view


def create_info_panel(width, solar_score, recommendation, reason, brightness, shadow_percent, bright_percent, color):
    panel = np.zeros((125, width, 3), dtype=np.uint8)

    cv2.putText(panel, f"Solar Score: {solar_score:.1f}%", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
    cv2.putText(panel, f"Recommendation: {recommendation}", (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
    cv2.putText(panel, f"Reason: {reason}", (16, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(panel, "Red overlay = shadow areas", (16, 113), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 255), 1)

    right_x = max(430, width - 300)
    cv2.putText(panel, f"Brightness: {brightness:.1f}", (right_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(panel, f"Bright Area: {bright_percent:.1f}%", (right_x, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(panel, f"Shadow Coverage: {shadow_percent:.1f}%", (right_x, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return panel


def build_ai_view(frame):
    global latest_metrics, total_frames_analyzed
    total_frames_analyzed += 1

    frame = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT))
    label, confidence = predict_frame(frame)
    color = get_color(label)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_equalized = cv2.equalizeHist(gray)

    solar_score, recommendation, reason, brightness, shadow_percent, bright_percent, shadow_mask = get_decision(
        label, confidence, gray
    )

    suitable_area = float(max(0, min(100, solar_score)))
    not_suitable = float(max(0, min(100, shadow_percent)))
    medium_area = float(max(0, 100 - suitable_area - not_suitable))
    sunlight_exposure = float(max(0, min(100, (brightness / 255) * 100)))

    metrics_now = {
        "suitable_area": round(suitable_area, 1),
        "medium_area": round(medium_area, 1),
        "not_suitable": round(not_suitable, 1),
        "sunlight_exposure": round(sunlight_exposure, 1),
        "obstacle_detection": "Active",
        "ai_classification": "Live",
        "label": label,
        "confidence": round(float(confidence), 1),
        "solar_score": round(float(solar_score), 1),
        "bright_area": round(float(bright_percent), 1),
        "shadow_coverage": round(float(shadow_percent), 1),
        "brightness": round(float(brightness), 1),
        "recommendation": recommendation,
        "reason": reason,
        "total_frames_analyzed": total_frames_analyzed,
        "excel_file": "logs/solar_analysis_log.xlsx",
        "excel_detail_rows": excel_detail_rows,
        "excel_average_rows": excel_average_rows,
        "next_average_in_seconds": latest_metrics.get("next_average_in_seconds", AVERAGE_INTERVAL_SECONDS),
    }
    latest_metrics = metrics_now
    maybe_log_to_excel(metrics_now)

    normal = add_shadow_overlay(frame.copy(), shadow_mask)
    thermal = cv2.applyColorMap(gray_equalized, cv2.COLORMAP_JET)
    solar_map = cv2.applyColorMap(gray_equalized, cv2.COLORMAP_INFERNO)

    normal = add_text(normal, "NORMAL + SHADOW", label, confidence, color)
    thermal = add_text(thermal, "THERMAL SIMULATION", label, confidence, color)
    solar_map = add_text(solar_map, "SOLAR HEAT MAP", label, confidence, color)

    combined = np.hstack((normal, thermal, solar_map))
    info_panel = create_info_panel(
        combined.shape[1], solar_score, recommendation, reason,
        brightness, shadow_percent, bright_percent, color
    )
    final_view = np.vstack((combined, info_panel))
    return cv2.resize(final_view, TARGET_SIZE)


def camera_worker():
    global latest_jpeg, latest_metrics
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Camera not found")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame_delay = 1.0 / STREAM_FPS

    while True:
        start = time.time()
        success, frame = cap.read()
        if not success:
            time.sleep(0.03)
            continue

        view = build_ai_view(frame)
        ok, buffer = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with latest_jpeg_lock:
                latest_jpeg = buffer.tobytes()

        elapsed = time.time() - start
        if elapsed < frame_delay:
            time.sleep(frame_delay - elapsed)


def start_background_worker():
    global worker_started
    with worker_lock:
        if worker_started:
            return
        worker_started = True
        threading.Thread(target=excel_writer_worker, daemon=True).start()
        threading.Thread(target=camera_worker, daemon=True).start()


def generate_frames():
    start_background_worker()
    boundary_sleep = 1.0 / STREAM_FPS

    while True:
        with latest_jpeg_lock:
            jpg = latest_jpeg

        if jpg is None:
            time.sleep(0.05)
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n"
               b"Cache-Control: no-store\r\n\r\n" + jpg + b"\r\n")
        time.sleep(boundary_sleep)


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "home.html")


@app.route("/home.html")
def home():
    return send_from_directory(BASE_DIR, "home.html")


@app.route("/live.html")
def live():
    start_background_worker()
    return send_from_directory(BASE_DIR, "live.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/metrics")
def metrics():
    start_background_worker()
    return jsonify(latest_metrics)


@app.route("/download_excel")
def download_excel():
    excel_bytes = finalize_excel_for_download()
    filename = f"solar_analysis_log_with_charts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    response = send_file(
        excel_bytes,
        as_attachment=True,
        download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        max_age=0,
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.route("/excel_status")
def excel_status():
    init_excel_file()
    return jsonify({
        "file": "logs/solar_analysis_log.xlsx",
        "download_url": "/download_excel",
        "detail_rows": excel_detail_rows,
        "average_rows": excel_average_rows,
        "next_average_in_seconds": latest_metrics.get("next_average_in_seconds", AVERAGE_INTERVAL_SECONDS),
    })


@app.route("/assets/<path:filename>")
def assets(filename):
    return send_from_directory(BASE_DIR / "assets", filename)


if __name__ == "__main__":
    init_excel_file()
    start_background_worker()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
