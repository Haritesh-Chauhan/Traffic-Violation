import streamlit as st
from PIL import Image
import cv2
import tempfile
import numpy as np
from ultralytics import YOLO

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SafeSight · Helmet Detection",
    layout="wide",
    page_icon="⛑️",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    return YOLO("models/Helmet_Detection/best.pt")

model = load_model()
print(model.names)
# ─────────────────────────────────────────────
#  CSS  —  clean white + vibrant accents
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap');

:root {
  --amber:   #F59E0B;
  --amber-l: #FEF3C7;
  --amber-m: #FDE68A;
  --green:   #10B981;
  --green-l: #D1FAE5;
  --red:     #EF4444;
  --red-l:   #FEE2E2;
  --blue:    #6366F1;
  --blue-l:  #EEF2FF;
  --gray-50: #F9FAFB;
  --gray-100:#F3F4F6;
  --gray-200:#E5E7EB;
  --gray-400:#9CA3AF;
  --gray-600:#4B5563;
  --gray-800:#1F2937;
  --shadow:  0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.05);
  --shadow-md:0 4px 6px -1px rgba(0,0,0,0.07), 0 2px 4px -1px rgba(0,0,0,0.05);
  --shadow-lg:0 10px 15px -3px rgba(0,0,0,0.08), 0 4px 6px -2px rgba(0,0,0,0.04);
  --radius:  12px;
}

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"] {
    background: #F8FAFC !important;
    color: var(--gray-800);
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.block-container { padding-top: 1.5rem !important; max-width: 1200px !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid var(--gray-200) !important;
    box-shadow: 2px 0 8px rgba(0,0,0,0.04);
}
[data-testid="stSidebar"] * { color: var(--gray-800) !important; }
[data-testid="stSidebar"] .stSlider label { color: var(--gray-600) !important; font-size: 12px !important; }

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: white;
    border-radius: 14px;
    padding: 5px;
    gap: 4px;
    border: 1px solid var(--gray-200);
    box-shadow: var(--shadow);
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 10px !important;
    color: var(--gray-400) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    padding: 8px 22px !important;
    background: transparent !important;
    border: none !important;
    transition: all 0.2s !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: var(--amber) !important;
    color: white !important;
    box-shadow: 0 2px 8px rgba(245,158,11,0.35) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none !important; }

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0rem !important;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

[data-testid="stDecoration"] {
    display: none !important;
}
/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #F59E0B 0%, #F97316 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    padding: 10px 0 !important;
    width: 100%;
    box-shadow: 0 4px 14px rgba(245,158,11,0.35) !important;
    transition: all 0.2s !important;
    letter-spacing: 0.3px;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(245,158,11,0.45) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: white !important;
    border: 2px dashed var(--gray-200) !important;
    border-radius: 14px !important;
    transition: all 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--amber) !important;
    background: var(--amber-l) !important;
}
[data-testid="stFileUploaderDropzone"] { background: transparent !important; }


            [data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] label {
    color: #F59E0B !important;
}
/* ── Camera input ── */
[data-testid="stCameraInput"] > div {
    border: 2px dashed var(--gray-200) !important;
    border-radius: 14px !important;
    background: white !important;
}

/* ── Images ── */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid var(--gray-200);
    box-shadow: var(--shadow-md);
}

/* ── Progress ── */
.stProgress > div > div {
    background: linear-gradient(90deg, #F59E0B, #10B981) !important;
    border-radius: 4px !important;
}

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: white !important;
    border: 1px solid var(--gray-200) !important;
    border-radius: 12px !important;
    padding: 16px !important;
    box-shadow: var(--shadow) !important;
}

/* ── Divider ── */
hr { border-color: var(--gray-200) !important; margin: 16px 0 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #F8FAFC; }
::-webkit-scrollbar-thumb { background: var(--gray-200); border-radius: 4px; }

/* ── Alerts ── */
[data-testid="stAlert"] { border-radius: 10px !important; font-size: 13px !important; }
[data-testid="stSuccessAlert"] {
    background: var(--green-l) !important;
    border-color: var(--green) !important;
    color: #065F46 !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] { color: var(--amber) !important; }

/* ── Slider ── */
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stThumbValue"] {
    color: var(--amber) !important;
}
.stSlider [role="slider"] { background: var(--amber) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def count_detections(results):
    helmet_count = 0
    nohelmet_count = 0

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = results[0].names[cls_id].lower().strip()

        # ignore weak predictions
        if conf < 0.50:
            continue

        if label == "helmet":
            helmet_count += 1
        elif label == "no_helmet":
            nohelmet_count += 1

    return helmet_count, nohelmet_count


def stat_card(icon, label, value, bg, text_color, border):
    return f"""
    <div style="background:{bg};border:1.5px solid {border};border-radius:14px;
                padding:18px 20px;box-shadow:0 2px 8px rgba(0,0,0,0.06);
                transition:transform 0.2s;cursor:default;
                display:flex;align-items:center;gap:14px;">
      <div style="font-size:28px;line-height:1">{icon}</div>
      <div>
        <div style="font-size:11px;font-weight:600;color:{text_color};
                    opacity:0.7;letter-spacing:0.5px;text-transform:uppercase">{label}</div>
        <div style="font-size:36px;font-weight:800;color:{text_color};line-height:1.1;margin-top:2px">{value}</div>
      </div>
    </div>"""


def section_header(icon, title, subtitle=""):
    sub = f'<div style="font-size:12px;color:var(--gray-400);margin-top:2px">{subtitle}</div>' if subtitle else ""
    return f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px">
      <div style="background:var(--amber-l);border-radius:8px;
                  padding:7px 9px;font-size:16px;line-height:1">{icon}</div>
      <div>
        <div style="font-weight:700;font-size:15px;color:var(--gray-800)">{title}</div>
        {sub}
      </div>
    </div>"""


def empty_state(icon, title, sub):
    return f"""
    <div style="border:2px dashed #E5E7EB;border-radius:16px;padding:60px 24px;
                text-align:center;background:white;margin-top:4px">
      <div style="font-size:48px;margin-bottom:12px">{icon}</div>
      <div style="font-weight:700;font-size:16px;color:var(--gray-600);margin-bottom:6px">{title}</div>
      <div style="font-size:13px;color:var(--gray-400)">{sub}</div>
    </div>"""


def pill(label, color, bg):
    return f"""<span style="background:{bg};color:{color};border-radius:20px;
                             padding:3px 12px;font-size:11px;font-weight:600;
                             letter-spacing:0.3px">{label}</span>"""


def card_wrap(content_fn):
    """Wraps a section in a white card."""
    st.markdown('<div style="background:white;border:1px solid #E5E7EB;border-radius:16px;padding:20px 22px;box-shadow:0 1px 3px rgba(0,0,0,0.06);margin-bottom:14px">', unsafe_allow_html=True)
    content_fn()
    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    # Logo block
    st.markdown("""
    <div style="padding:8px 0 16px">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px">
        <div style="background:linear-gradient(135deg,#F59E0B,#F97316);border-radius:10px;
                    padding:8px 10px;font-size:20px;box-shadow:0 4px 12px rgba(245,158,11,0.3)">⛑️</div>
        <div>
          <div style="font-weight:800;font-size:18px;color:#1F2937;letter-spacing:-0.3px">VigiTraffic</div>
          <div style="font-size:10px;color:#9CA3AF;font-family:'DM Mono',monospace;letter-spacing:0.5px">HELMET DETECTION</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Status badge
    st.markdown("""
    <div style="background:#D1FAE5;border:1px solid #6EE7B7;border-radius:10px;
                padding:10px 14px;margin-bottom:16px;display:flex;align-items:center;gap:8px">
      <div style="width:8px;height:8px;border-radius:50%;background:#10B981;
                  box-shadow:0 0 0 3px rgba(16,185,129,0.2)"></div>
      <div>
        <div style="font-size:12px;font-weight:700;color:#065F46">Model Ready</div>
        <div style="font-size:10px;color:#6EE7B7;font-family:'DM Mono',monospace">YOLOv8 </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr>', unsafe_allow_html=True)

    # Settings
    st.markdown('<div style="font-size:11px;font-weight:700;color:#9CA3AF;letter-spacing:0.8px;text-transform:uppercase;margin-bottom:10px">Detection Settings</div>', unsafe_allow_html=True)
    conf = st.slider("Confidence Threshold", 0.1, 1.0, 0.45, 0.05)
    iou  = st.slider("IoU Threshold",        0.1, 1.0, 0.45, 0.05)

    st.markdown('<hr>', unsafe_allow_html=True)

    # How to use
    st.markdown("""
    <div style="font-size:11px;font-weight:700;color:#9CA3AF;
                letter-spacing:0.8px;text-transform:uppercase;margin-bottom:10px">How to Use</div>
    <div style="display:flex;flex-direction:column;gap:8px">
      <div style="display:flex;align-items:flex-start;gap:10px">
        <div style="background:#FEF3C7;border-radius:6px;padding:4px 6px;font-size:12px;flex-shrink:0">📸</div>
        <div style="font-size:12px;color:#4B5563;line-height:1.5">Upload an <b>image</b> for instant single-frame analysis</div>
      </div>
      <div style="display:flex;align-items:flex-start;gap:10px">
        <div style="background:#EEF2FF;border-radius:6px;padding:4px 6px;font-size:12px;flex-shrink:0">🎬</div>
        <div style="font-size:12px;color:#4B5563;line-height:1.5">Upload a <b>video</b> for frame-by-frame detection</div>
      </div>
      <div style="display:flex;align-items:flex-start;gap:10px">
        <div style="background:#D1FAE5;border-radius:6px;padding:4px 6px;font-size:12px;flex-shrink:0">📡</div>
        <div style="font-size:12px;color:#4B5563;line-height:1.5">Use your <b>camera</b> to detect in real time</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr>', unsafe_allow_html=True)
  


# ─────────────────────────────────────────────
#  TOP HEADER
# ─────────────────────────────────────────────
col_title, col_badges = st.columns([3, 2])
with col_title:
    st.markdown("""
    <div style="margin-bottom:4px">
      <span style="font-size:26px;font-weight:800;color:#1F2937;letter-spacing:-0.5px">Helmet Detection</span>
      <span style="font-size:14px;font-weight:500;color:#9CA3AF;margin-left:10px">Safety Compliance System</span>
    </div>
    <div style="font-size:13px;color:#6B7280">
      Automatically detects helmet violations from images, videos and live camera feed
    </div>
    """, unsafe_allow_html=True)
with col_badges:
    st.markdown(f"""
    <div style="display:flex;gap:8px;align-items:center;justify-content:flex-end;padding-top:8px;flex-wrap:wrap">
      <span style="background:#FEF3C7;color:#92400E;border-radius:20px;padding:4px 12px;font-size:11px;font-weight:600">⚙ conf={conf:.0%}</span>
      <span style="background:#EEF2FF;color:#3730A3;border-radius:20px;padding:4px 12px;font-size:11px;font-weight:600">⚙ iou={iou:.0%}</span>
      <span style="background:#D1FAE5;color:#065F46;border-radius:20px;padding:4px 12px;font-size:11px;font-weight:600">● YOLOv8</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr style="margin:14px 0 20px">', unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📸  Upload Image", "🎬  Upload Video", "📡  Live Camera"])


# ══════════════════════════════════════════════
#  TAB 1 — IMAGE
# ══════════════════════════════════════════════
with tab1:
    # Upload card
    st.markdown("""
    <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                padding:20px 22px;box-shadow:0 1px 3px rgba(0,0,0,0.05);margin-bottom:14px">
    """, unsafe_allow_html=True)
    st.markdown(section_header("📸", "Upload Image", "JPG · PNG · JPEG · JFIF"), unsafe_allow_html=True)
    img_file = st.file_uploader("", type=["jpg","png","jpeg","jfif"], key="img", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    if img_file:
        image = Image.open(img_file)
        col_orig, col_res = st.columns(2, gap="large")

        with col_orig:
            st.markdown("""
            <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                        padding:16px;box-shadow:0 1px 3px rgba(0,0,0,0.05)">
            """, unsafe_allow_html=True)
            st.markdown('<div style="font-size:12px;font-weight:700;color:#9CA3AF;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:10px">Original Image</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        result_slot = col_res.empty()
        result_slot.markdown("""
        <div style="background:#F9FAFB;border:2px dashed #E5E7EB;border-radius:16px;
                    padding:16px;height:100%;display:flex;flex-direction:column;
                    align-items:center;justify-content:center;min-height:280px;text-align:center">
          <div style="font-size:32px;margin-bottom:8px;opacity:0.3">🔍</div>
          <div style="font-size:13px;color:#9CA3AF">Detection result will appear here</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        btn_col, _ = st.columns([1, 2])
        with btn_col:
            detect = st.button("🔍  Run Helmet Detection", key="img_btn")

        if detect:
            with st.spinner("Analyzing image..."):
                results  = model(image, conf=conf, iou=iou)
                annotated = results[0].plot()
                h, no    = count_detections(results)

            with result_slot.container():
                st.markdown("""
                <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                            padding:16px;box-shadow:0 1px 3px rgba(0,0,0,0.05)">
                """, unsafe_allow_html=True)
                st.markdown('<div style="font-size:12px;font-weight:700;color:#9CA3AF;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:10px">Detection Result</div>', unsafe_allow_html=True)
                st.image(annotated, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Stat cards
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            total = h + no
            pct   = int(h / total * 100) if total else 0
            c1, c2, c3, c4 = st.columns(4, gap="small")
            c1.markdown(stat_card("🪖", "With Helmet",   h,       "#D1FAE5", "#065F46", "#6EE7B7"), unsafe_allow_html=True)
            c2.markdown(stat_card("⚠️", "No Helmet",     no,      "#FEE2E2", "#991B1B", "#FCA5A5"), unsafe_allow_html=True)
            c3.markdown(stat_card("👥", "Total Persons", total,   "#EEF2FF", "#3730A3", "#A5B4FC"), unsafe_allow_html=True)
            c4.markdown(stat_card("✅", "Compliance",    f"{pct}%","#FEF3C7", "#92400E", "#FCD34D"), unsafe_allow_html=True)

    else:
        st.markdown(empty_state("📸", "No image uploaded yet", "Drop an image file above to get started"), unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 2 — VIDEO
# ══════════════════════════════════════════════
with tab2:
    st.markdown("""
    <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                padding:20px 22px;box-shadow:0 1px 3px rgba(0,0,0,0.05);margin-bottom:14px">
    """, unsafe_allow_html=True)
    st.markdown(section_header("🎬", "Upload Video", "MP4 · MOV · AVI · WEBM"), unsafe_allow_html=True)
    video_file = st.file_uploader("", type=["mp4","mov","avi","webm"], key="vid", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(video_file.read())

        # init session counts
        for k in ["v_h","v_no","v_frm"]:
            if k not in st.session_state: st.session_state[k] = 0

        col_vid, col_side = st.columns([3, 1], gap="large")

        with col_side:
            st.markdown("""
            <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                        padding:16px;box-shadow:0 1px 3px rgba(0,0,0,0.05)">
            <div style="font-size:12px;font-weight:700;color:#9CA3AF;letter-spacing:0.5px;
                        text-transform:uppercase;margin-bottom:12px">Live Counts</div>
            """, unsafe_allow_html=True)
            ph_h   = st.empty()
            ph_no  = st.empty()
            ph_frm = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)

            def refresh_counts():
                ph_h.markdown(stat_card("🪖","With Helmet", st.session_state.v_h,   "#D1FAE5","#065F46","#6EE7B7"), unsafe_allow_html=True)
                ph_no.markdown(stat_card("⚠️","No Helmet",  st.session_state.v_no,  "#FEE2E2","#991B1B","#FCA5A5"), unsafe_allow_html=True)
                ph_frm.markdown(stat_card("🎞","Frames",    st.session_state.v_frm, "#EEF2FF","#3730A3","#A5B4FC"), unsafe_allow_html=True)

            refresh_counts()

        with col_vid:
            st.markdown("""
            <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                        padding:16px;box-shadow:0 1px 3px rgba(0,0,0,0.05)">
            <div style="font-size:12px;font-weight:700;color:#9CA3AF;letter-spacing:0.5px;
                        text-transform:uppercase;margin-bottom:10px">Detection Preview</div>
            """, unsafe_allow_html=True)
            stframe   = st.empty()
            prog_bar  = st.empty()
            st.markdown('</div>', unsafe_allow_html=True)

        btn_col2, reset_col2 = st.columns([2, 1])
        with btn_col2:
            start = st.button("▶  Start Video Detection", key="vid_btn")
        with reset_col2:
            if st.button("↺  Reset Counts", key="vid_reset"):
                st.session_state.v_h = st.session_state.v_no = st.session_state.v_frm = 0
                refresh_counts()

        if start:
            st.session_state.v_h = st.session_state.v_no = st.session_state.v_frm = 0
            cap       = cv2.VideoCapture(tfile.name)
            total_frm = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            fps_src   = cap.get(cv2.CAP_PROP_FPS) or 25
            skip      = max(1, int(fps_src // 8))
            idx       = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                idx += 1
                if idx % skip != 0: continue

                results   = model(frame, conf=conf, iou=iou, verbose=False)
                annotated = results[0].plot()
                h, no     = count_detections(results)

                st.session_state.v_h   += h
                st.session_state.v_no  += no
                st.session_state.v_frm += 1

                stframe.image(annotated, channels="BGR", use_container_width=True)
                prog_bar.progress(min(int(idx / total_frm * 100), 100))
                refresh_counts()

            cap.release()
            st.success(f"✅ Done! Processed {st.session_state.v_frm} frames · Compliance: {int(st.session_state.v_h/(st.session_state.v_h+st.session_state.v_no)*100) if (st.session_state.v_h+st.session_state.v_no) else 0}%")
    else:
        st.markdown(empty_state("🎬","No video uploaded yet","Drop a video file above to begin frame-by-frame detection"), unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  TAB 3 — CAMERA
# ══════════════════════════════════════════════
with tab3:
    st.markdown("""
    <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                padding:20px 22px;box-shadow:0 1px 3px rgba(0,0,0,0.05);margin-bottom:14px">
    """, unsafe_allow_html=True)
    st.markdown(section_header("📡", "Live Camera", "Take a photo to detect helmets instantly"), unsafe_allow_html=True)
    cam_img = st.camera_input("", label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    if cam_img:
        image = Image.open(cam_img).convert("RGB")
        col_a, col_b = st.columns(2, gap="large")

        with col_a:
            st.markdown("""
            <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                        padding:16px;box-shadow:0 1px 3px rgba(0,0,0,0.05)">
            """, unsafe_allow_html=True)
            st.markdown('<div style="font-size:12px;font-weight:700;color:#9CA3AF;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:10px">Captured Frame</div>', unsafe_allow_html=True)
            st.image(cam_img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        res_slot = col_b.empty()
        res_slot.markdown("""
        <div style="background:#F9FAFB;border:2px dashed #E5E7EB;border-radius:16px;
                    padding:16px;min-height:280px;display:flex;flex-direction:column;
                    align-items:center;justify-content:center;text-align:center">
          <div style="font-size:32px;margin-bottom:8px;opacity:0.3">🔍</div>
          <div style="font-size:13px;color:#9CA3AF">Press Analyze to detect</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        btn_col3, _ = st.columns([1, 2])
        with btn_col3:
            analyze = st.button("🔍  Analyze Frame", key="cam_btn")

        if analyze:
            with st.spinner("Detecting..."):
                results   = model(image, conf=conf, iou=iou)
                annotated = results[0].plot()
                h, no     = count_detections(results)

            with res_slot.container():
                st.markdown("""
                <div style="background:white;border:1px solid #E5E7EB;border-radius:16px;
                            padding:16px;box-shadow:0 1px 3px rgba(0,0,0,0.05)">
                """, unsafe_allow_html=True)
                st.markdown('<div style="font-size:12px;font-weight:700;color:#9CA3AF;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:10px">Detection Result</div>', unsafe_allow_html=True)
                st.image(annotated, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            total = h + no
            pct   = int(h / total * 100) if total else 0
            c1, c2, c3, c4 = st.columns(4, gap="small")
            c1.markdown(stat_card("🪖","With Helmet",   h,       "#D1FAE5","#065F46","#6EE7B7"), unsafe_allow_html=True)
            c2.markdown(stat_card("⚠️","No Helmet",     no,      "#FEE2E2","#991B1B","#FCA5A5"), unsafe_allow_html=True)
            c3.markdown(stat_card("👥","Total Persons", total,   "#EEF2FF","#3730A3","#A5B4FC"), unsafe_allow_html=True)
            c4.markdown(stat_card("✅","Compliance",    f"{pct}%","#FEF3C7","#92400E","#FCD34D"), unsafe_allow_html=True)
    else:
        st.markdown(empty_state("📡","Camera not active","Allow camera access above and take a snapshot"), unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown('<hr style="margin:28px 0 14px">', unsafe_allow_html=True)
st.markdown("""
<div style="display:flex;justify-content:space-between;align-items:center">
  <div style="display:flex;align-items:center;gap:10px">
    <div style="background:linear-gradient(135deg,#F59E0B,#F97316);border-radius:8px;
                padding:5px 7px;font-size:14px">⛑️</div>
    <div>
      <div style="font-size:13px;font-weight:700;color:#1F2937">VigiTraffic </div>
      <div style="font-size:10px;color:#9CA3AF;font-family:'DM Mono',monospace">Helmet Detection System · YOLOv8</div>
    </div>
  </div>
 
</div>
""", unsafe_allow_html=True)