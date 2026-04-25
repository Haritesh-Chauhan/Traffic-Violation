
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import easyocr
import tempfile
import time

st.title("🚗 License Plate Detector")

# ── Sidebar settings ───────────────────────────
model_path = st.sidebar.text_input("Model path", value="Licence_plate_best.pt")
confidence = st.sidebar.slider("Confidence", 0.1, 1.0, 0.5, 0.05)

# ── Load model & OCR ───────────────────────────
@st.cache_resource
def load_model(path):
    return YOLO(path)

@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'], gpu=False)

model = load_model(model_path)
reader = load_ocr()

# ── Detect function ────────────────────────────
def detect(frame):
    texts = []
    for result in model(frame, conf=confidence, verbose=False):
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]
            ocr_out = reader.readtext(crop)
            text = " ".join([r[1] for r in ocr_out]).upper() if ocr_out else ""
            if text:
                texts.append(text)
            label = text if text else f"{box.conf[0].item():.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame, texts

# ── Mode selector ──────────────────────────────
mode = st.radio("Input type:", ["📷 Image", "🎥 Video", "📹 Live Camera"], horizontal=True)

# ── IMAGE ──────────────────────────────────────
if mode == "📷 Image":
    file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    if file and st.button("Detect"):
        img = cv2.cvtColor(np.array(Image.open(file).convert("RGB")), cv2.COLOR_RGB2BGR)
        result, texts = detect(img)
        st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), use_container_width=True)
        if texts:
            st.success("Plates: " + ", ".join(texts))

# ── VIDEO ──────────────────────────────────────
elif mode == "🎥 Video":
    file = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])
    if file and st.button("Detect"):
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(file.read())
        tfile.close()

        cap = cv2.VideoCapture(tfile.name)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        w, h = int(cap.get(3)), int(cap.get(4))
        out_path = tempfile.mktemp(suffix=".mp4")
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        progress = st.progress(0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            out.write(detect(frame)[0])
            count += 1
            if total > 0:
                progress.progress(count / total)

        cap.release()
        out.release()

        st.video(out_path)
        with open(out_path, "rb") as f:
            st.download_button("⬇️ Download", f, "output.mp4", "video/mp4")

# ── LIVE CAMERA ────────────────────────────────
elif mode == "📹 Live Camera":
    run = st.toggle("Start Camera")
    placeholder = st.empty()

    if run:
        cap = cv2.VideoCapture(0)
        while run:
            ret, frame = cap.read()
            if not ret:
                break
            frame, texts = detect(frame)
            placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            time.sleep(0.03)
        cap.release()