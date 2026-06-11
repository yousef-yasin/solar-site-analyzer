import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("solar_model.h5")

with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

IMG_SIZE = (224, 224)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not found")
    exit()

def get_color(label):
    if label == "suitable":
        return (0, 255, 0)
    elif label == "medium":
        return (0, 255, 255)
    else:
        return (0, 0, 255)

def get_decision(label, confidence, gray):
    brightness = np.mean(gray)
    shadow_mask = gray < 65
    dark_percent = np.sum(shadow_mask) / gray.size * 100
    bright_percent = np.sum(gray > 180) / gray.size * 100

    if label == "suitable":
        solar_score = min(100, 75 + confidence * 0.25)
        recommendation = "Recommended for Solar Panels"
        reason = "High light level and low shadow coverage"
    elif label == "medium":
        solar_score = min(74, 45 + confidence * 0.25)
        recommendation = "Needs More Analysis"
        reason = "Moderate light or partial shadow detected"
    else:
        solar_score = max(0, 40 - dark_percent * 0.3)
        recommendation = "Not Recommended"
        reason = "Low light or high shadow coverage detected"

    return solar_score, recommendation, reason, brightness, dark_percent, bright_percent, shadow_mask

def add_shadow_overlay(frame, shadow_mask):
    overlay = frame.copy()
    overlay[shadow_mask] = (0, 0, 255)
    result = cv2.addWeighted(frame, 0.75, overlay, 0.25, 0)
    return result

def add_text(view, title, label, confidence, color):
    cv2.putText(view, title, (45, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(view, f"{label}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(view, f"{confidence:.1f}%", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return view

def create_info_panel(width, solar_score, recommendation, reason,
                      brightness, shadow_percent, bright_percent, color):
    panel = np.zeros((145, width, 3), dtype=np.uint8)

    cv2.putText(panel, f"Solar Score: {solar_score:.1f}%", (25, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.putText(panel, f"Recommendation: {recommendation}", (25, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(panel, f"Reason: {reason}", (25, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(panel, "Red overlay = shadow areas", (25, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

    cv2.putText(panel, f"Brightness: {brightness:.1f}", (760, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(panel, f"Bright Area: {bright_percent:.1f}%", (760, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(panel, f"Shadow Coverage: {shadow_percent:.1f}%", (760, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return panel

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (420, 315))

    img = cv2.resize(frame, IMG_SIZE)
    img = img.astype("float32")
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img, verbose=0)
    idx = np.argmax(preds[0])
    label = class_names[idx]
    confidence = preds[0][idx] * 100
    color = get_color(label)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_equalized = cv2.equalizeHist(gray)

    solar_score, recommendation, reason, brightness, shadow_percent, bright_percent, shadow_mask = get_decision(
        label, confidence, gray
    )

    normal = add_shadow_overlay(frame.copy(), shadow_mask)
    thermal = cv2.applyColorMap(gray_equalized, cv2.COLORMAP_JET)
    solar_map = cv2.applyColorMap(gray_equalized, cv2.COLORMAP_INFERNO)

    normal = add_text(normal, "NORMAL + SHADOW", label, confidence, color)
    thermal = add_text(thermal, "THERMAL SIMULATION", label, confidence, color)
    solar_map = add_text(solar_map, "SOLAR HEAT MAP", label, confidence, color)

    combined = np.hstack((normal, thermal, solar_map))

    info_panel = create_info_panel(
        combined.shape[1],
        solar_score,
        recommendation,
        reason,
        brightness,
        shadow_percent,
        bright_percent,
        color
    )

    final_view = np.vstack((combined, info_panel))

    cv2.imshow("Solar AI - Shadow Detection System", final_view)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()