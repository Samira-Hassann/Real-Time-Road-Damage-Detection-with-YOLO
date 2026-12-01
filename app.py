
import os
import cv2
import gdown
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
from ultralytics import YOLO


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="RoadCare AI | Road Damage Intelligence",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# COLORS
# =========================================================

NAVY = "#101C2C"
NAVY_LIGHT = "#1C3045"
ORANGE = "#FF8A32"
CYAN = "#36C5D9"
WHITE = "#F1F5F9"
MUTED = "#A9B8C9"

CLASS_COLORS = {
    "alligator": "#F97316",
    "block": "#EAB308",
    "crack": "#FB7185",
    "edge": "#A78BFA",
    "longitudinal": "#38BDF8",
    "pothole": "#EF4444",
    "transverse": "#2DD4BF",
}


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #101C2C;
    --navy-light: #1C3045;
    --orange: #FF8A32;
    --cyan: #36C5D9;
    --white: #F1F5F9;
    --muted: #A9B8C9;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(54,197,217,0.09), transparent 32%),
        radial-gradient(ellipse at 90% 5%, rgba(255,138,50,0.10), transparent 30%),
        #101C2C;
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1C3045 0%, #101C2C 100%);
    border-right: 1px solid rgba(169,184,201,0.12);
}

section[data-testid="stSidebar"] * {
    color: #F1F5F9;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #A9B8C9;
}

section[data-testid="stSidebar"] hr {
    border-color: rgba(169,184,201,0.15);
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 38px 40px;
    border-radius: 25px;
    border: 1px solid rgba(54,197,217,0.20);
    background:
        linear-gradient(115deg, #1C3045 0%, #15283D 55%, #172A3E 100%);
    box-shadow: 0 15px 45px rgba(0,0,0,0.16);
    margin-bottom: 28px;
}

.hero::before {
    content: "";
    position: absolute;
    width: 320px;
    height: 320px;
    border-radius: 50%;
    right: -100px;
    top: -190px;
    background: rgba(255,138,50,0.16);
    filter: blur(30px);
}

.hero::after {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    border-radius: 50%;
    right: 170px;
    bottom: -190px;
    background: rgba(54,197,217,0.14);
    filter: blur(30px);
}

.hero-content {
    position: relative;
    z-index: 2;
}

.brand-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255,138,50,0.12);
    color: #FFB16F;
    border: 1px solid rgba(255,138,50,0.30);
    padding: 8px 14px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.3px;
}

.hero-title {
    font-size: clamp(34px, 4vw, 49px);
    font-weight: 800;
    letter-spacing: -1.8px;
    line-height: 1.2;
    color: #F1F5F9;
    margin: 19px 0 10px;
}

.hero-title span {
    background: linear-gradient(90deg, #FF8A32, #FFD09C);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-description {
    color: #B8C7D7;
    font-size: 14px;
    line-height: 1.9;
    max-width: 680px;
}

.hero-bottom {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 23px;
}

.hero-chip {
    background: rgba(54,197,217,0.09);
    border: 1px solid rgba(54,197,217,0.20);
    color: #8DE5EF;
    padding: 8px 13px;
    border-radius: 9px;
    font-size: 11px;
    font-weight: 700;
}

/* SECTION HEADINGS */

.section-heading {
    display: flex;
    align-items: center;
    gap: 11px;
    margin: 30px 0 17px;
}

.section-icon {
    width: 38px;
    height: 38px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 11px;
    background: rgba(255,138,50,0.13);
    border: 1px solid rgba(255,138,50,0.22);
    font-size: 17px;
    flex-shrink: 0;
}

.section-title {
    font-size: 19px;
    font-weight: 800;
    color: #F1F5F9;
}

.section-subtitle {
    font-size: 11px;
    color: #91A5B9;
    margin-top: 3px;
}

/* METRICS */

.metric-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(145deg, #223A50, #1A3045);
    border: 1px solid rgba(169,184,201,0.13);
    border-radius: 17px;
    padding: 20px;
    min-height: 120px;
}

.metric-card::after {
    content: "";
    position: absolute;
    width: 100px;
    height: 100px;
    right: -45px;
    top: -50px;
    border-radius: 50%;
    background: rgba(54,197,217,0.09);
    filter: blur(10px);
}

.metric-label {
    color: #A9B8C9;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

.metric-value {
    color: #F1F5F9;
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
    line-height: 1.2;
}

.metric-caption {
    color: #8DA4B9;
    font-size: 10px;
    margin-top: 6px;
}

.metric-orange .metric-value {
    color: #FF9B50;
}

.metric-cyan .metric-value {
    color: #58D8E7;
}

/* IMAGE PANELS */

.image-panel {
    background: linear-gradient(145deg, #1C3045, #172A3E);
    border: 1px solid rgba(169,184,201,0.14);
    border-radius: 15px;
    padding: 13px 15px;
    margin-bottom: 10px;
}

.image-panel-title {
    color: #F1F5F9;
    font-weight: 800;
    font-size: 13px;
}

/* DETECTION CARDS */

.detection-card {
    background: linear-gradient(145deg, #223A50, #1A3045);
    border: 1px solid rgba(169,184,201,0.13);
    border-radius: 15px;
    padding: 16px;
    margin-bottom: 10px;
}

.detection-name {
    color: #F1F5F9;
    font-size: 13px;
    font-weight: 800;
}

.detection-meta {
    color: #91A5B9;
    font-size: 10px;
    margin-top: 7px;
}

/* UPLOADER */

[data-testid="stFileUploader"] {
    background: rgba(28,48,69,0.65);
    border: 1px dashed rgba(54,197,217,0.40);
    border-radius: 17px;
    padding: 14px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small {
    color: #C4D2DF !important;
}

[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #FF8A32, #FFB15C) !important;
    color: #172A3E !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(100deg, #FF8A32, #FFB15C);
    color: #172A3E !important;
    border: none;
    border-radius: 11px;
    padding: 10px 20px;
    font-weight: 800;
    transition: 0.25s ease;
}

.stButton > button:hover {
    box-shadow: 0 0 22px rgba(255,138,50,0.28);
    transform: translateY(-2px);
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid rgba(169,184,201,0.15);
}

.stTabs [data-baseweb="tab"] {
    color: #A9B8C9;
    background: transparent;
    border-radius: 9px 9px 0 0;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    color: #FFAB69 !important;
    border-bottom: 2px solid #FF8A32 !important;
}

/* DATAFRAME */

[data-testid="stDataFrame"] {
    border: 1px solid rgba(169,184,201,0.15);
    border-radius: 13px;
    overflow: hidden;
}

/* EXPANDER */

[data-testid="stExpander"] {
    background: rgba(28,48,69,0.60);
    border: 1px solid rgba(169,184,201,0.13);
    border-radius: 13px;
}

[data-testid="stExpander"] summary {
    color: #F1F5F9;
}

/* EMPTY STATE */

.empty-state {
    text-align: center;
    padding: 38px 20px;
    background: linear-gradient(145deg, #1C3045, #172A3E);
    border: 1px dashed rgba(54,197,217,0.35);
    border-radius: 17px;
    margin-top: 10px;
}

.empty-icon {
    font-size: 43px;
}

.empty-title {
    color: #F1F5F9;
    font-size: 18px;
    font-weight: 800;
    margin-top: 12px;
}

.empty-description {
    color: #91A5B9;
    font-size: 12px;
    margin-top: 8px;
}

/* FOOTER */

.footer {
    text-align: center;
    margin-top: 45px;
    padding: 25px 15px;
    border-top: 1px solid rgba(169,184,201,0.13);
    color: #8197AA;
    font-size: 11px;
    line-height: 2;
}

.footer-brand {
    font-size: 18px;
    font-weight: 800;
    color: #F1F5F9;
    margin-bottom: 5px;
}

.footer-brand span {
    color: #FF9B50;
}

.footer-subtitle {
    color: #637C91;
    font-size: 10px;
}

/* SLIDERS */

.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: #FF8A32;
    border-color: #FF8A32;
}

.stSlider [data-testid="stTickBar"] {
    background-color: rgba(54,197,217,0.2);
}

/* SELECTBOX */

.stSelectbox > div > div {
    background-color: #223A50;
    border-color: rgba(169,184,201,0.2);
    color: #F1F5F9;
}

/* ALERTS */

.stAlert {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL CONFIGURATION
# =========================================================

DRIVE_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
WEIGHTS_PATH = "best.pt"


def download_weights_from_drive(file_id, output_path):

    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return output_path

    url = f"https://drive.google.com/uc?id={file_id}"

    with st.spinner("Downloading YOLO model weights..."):
        gdown.download(url, output_path, quiet=False)

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError("Model weights could not be downloaded.")

    with open(output_path, "rb") as f:
        header = f.read(100)

    if b"<html" in header.lower() or b"<!doctype" in header.lower():
        os.remove(output_path)
        raise RuntimeError(
            "Google Drive returned an HTML page instead of model weights. "
            "Check the file sharing permissions."
        )

    return output_path


@st.cache_resource
def load_model(file_id, weights_path):

    resolved_path = download_weights_from_drive(
        file_id,
        weights_path
    )

    return YOLO(resolved_path)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 12px 0 24px 0;">
        <div style="display:flex; align-items:center; gap:12px;">

            <div style="
                width:45px;
                height:45px;
                border-radius:13px;
                background:linear-gradient(135deg,#FF8A32,#FFC078);
                display:flex;
                align-items:center;
                justify-content:center;
                font-size:23px;
                box-shadow:0 5px 20px rgba(255,138,50,0.20);">
                🛣️
            </div>

            <div>
                <div style="font-size:20px;font-weight:800;color:#F1F5F9;">
                    RoadCare <span style="color:#FF9B50;">AI</span>
                </div>
                <div style="font-size:9px;letter-spacing:1.5px;color:#91A5B9;">
                    ROAD INTELLIGENCE
                </div>
            </div>

        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### ⚙️ Detection Settings")
    st.caption("Customize the model inference parameters.")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    iou = st.slider(
        "IoU Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )

    imgsz = st.selectbox(
        "Image Size",
        options=[416, 512, 640],
        index=2,
    )

    st.markdown("---")

    st.markdown("### 🧠 Model Information")

    st.markdown("""
    <div style="
        background:rgba(54,197,217,0.07);
        border:1px solid rgba(54,197,217,0.18);
        border-radius:13px;
        padding:14px;">

        <div style="font-size:12px;color:#8DE5EF;font-weight:800;">
            YOLOv26s
        </div>

        <div style="
            font-size:10px;
            color:#A9B8C9;
            margin-top:7px;
            line-height:1.9;">
            Custom-trained road damage detection model.
            <br>7 road damage categories.
            <br>Image-based inference.
        </div>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div style="font-size:10px;color:#8197AA;line-height:1.9;">
        <b style="color:#FF9B50;">SUPPORTED CLASSES</b><br>
        Alligator · Block · Crack · Edge<br>
        Longitudinal · Pothole · Transverse
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-content">

        <div class="brand-tag">
            🛣️ &nbsp; AI-POWERED ROAD INSPECTION
        </div>

        <div class="hero-title">
            RoadCare <span>AI</span>
        </div>

        <div class="hero-description">
            Intelligent road damage detection powered by deep learning.
            Analyze road images, identify damaged areas, and visualize
            detected defects with an automated AI inspection system.
        </div>

        <div class="hero-bottom">
            <div class="hero-chip">⚡ YOLOv26s</div>
            <div class="hero-chip">🎯 7 Damage Classes</div>
            <div class="hero-chip">🔍 Image Inference</div>
        </div>

    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL
# =========================================================

try:

    model = load_model(
        DRIVE_FILE_ID,
        WEIGHTS_PATH
    )

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# =========================================================
# UPLOAD SECTION
# =========================================================

st.markdown("""
<div class="section-heading">

    <div class="section-icon">📤</div>

    <div>
        <div class="section-title">Upload Road Image</div>
        <div class="section-subtitle">
            Select an image to start the road damage inspection
        </div>
    </div>

</div>
""", unsafe_allow_html=True)


uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)


if uploaded_file is None:

    st.markdown("""
    <div class="empty-state">

        <div class="empty-icon">🛣️</div>

        <div class="empty-title">
            Ready for Road Inspection
        </div>

        <div class="empty-description">
            Upload a road image to detect and analyze potential damage.
        </div>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# INFERENCE
# =========================================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        img_array = np.array(image)

        st.markdown("""
        <div class="section-heading">

            <div class="section-icon">🔍</div>

            <div>
                <div class="section-title">Road Damage Analysis</div>
                <div class="section-subtitle">
                    AI-powered detection and visual inspection
                </div>
            </div>

        </div>
        """, unsafe_allow_html=True)


        # Run YOLO inference
        with st.spinner("Analyzing road image..."):

            results = model.predict(
                source=img_array,
                conf=confidence,
                iou=iou,
                imgsz=imgsz,
                verbose=False,
            )

        result = results[0]

        # Annotated image
        annotated_image = result.plot()

        annotated_image = cv2.cvtColor(
            annotated_image,
            cv2.COLOR_BGR2RGB
        )


        # =================================================
        # EXTRACT DETECTIONS
        # =================================================

        boxes = result.boxes
        detection_data = []

        if boxes is not None and len(boxes) > 0:

            for box in boxes:

                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]

                conf = float(box.conf[0].item())

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detection_data.append({
                    "Class": str(class_name),
                    "Confidence": conf,
                    "X1": round(x1, 2),
                    "Y1": round(y1, 2),
                    "X2": round(x2, 2),
                    "Y2": round(y2, 2),
                })


        detections_df = pd.DataFrame(detection_data)

        total_detections = len(detection_data)

        average_confidence = (
            np.mean([d["Confidence"] for d in detection_data]) * 100
            if total_detections > 0
            else 0
        )

        detected_classes = (
            len(set(d["Class"] for d in detection_data))
            if total_detections > 0
            else 0
        )


        # =================================================
        # METRICS
        # =================================================

        m1, m2, m3 = st.columns(3)

        with m1:

            st.markdown(f"""
            <div class="metric-card metric-orange">

                <div class="metric-label">
                    Total Detections
                </div>

                <div class="metric-value">
                    {total_detections}
                </div>

                <div class="metric-caption">
                    Detected road defects
                </div>

            </div>
            """, unsafe_allow_html=True)


        with m2:

            st.markdown(f"""
            <div class="metric-card metric-cyan">

                <div class="metric-label">
                    Average Confidence
                </div>

                <div class="metric-value">
                    {average_confidence:.1f}%
                </div>

                <div class="metric-caption">
                    Across detected objects
                </div>

            </div>
            """, unsafe_allow_html=True)


        with m3:

            st.markdown(f"""
            <div class="metric-card">

                <div class="metric-label">
                    Damage Categories
                </div>

                <div class="metric-value">
                    {detected_classes}
                </div>

                <div class="metric-caption">
                    Unique detected classes
                </div>

            </div>
            """, unsafe_allow_html=True)


        # =================================================
        # IMAGE COMPARISON
        # =================================================

        st.markdown("""
        <div class="section-heading">

            <div class="section-icon">🖼️</div>

            <div>
                <div class="section-title">Visual Comparison</div>
                <div class="section-subtitle">
                    Original image versus AI detection output
                </div>
            </div>

        </div>
        """, unsafe_allow_html=True)


        col1, col2 = st.columns(2, gap="large")

        with col1:

            st.markdown("""
            <div class="image-panel">
                <div class="image-panel-title">
                    📷 Original Image
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.image(
                image,
                use_container_width=True,
            )


        with col2:

            st.markdown("""
            <div class="image-panel">
                <div class="image-panel-title">
                    🎯 Detection Results
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.image(
                annotated_image,
                use_container_width=True,
            )


        # =================================================
        # DETECTION SUMMARY
        # =================================================

        st.markdown("""
        <div class="section-heading">

            <div class="section-icon">📊</div>

            <div>
                <div class="section-title">Detection Summary</div>
                <div class="section-subtitle">
                    Breakdown of detected road damage categories
                </div>
            </div>

        </div>
        """, unsafe_allow_html=True)


        if total_detections > 0:

            class_counts = (
                detections_df["Class"]
                .value_counts()
                .to_dict()
            )

            class_columns = st.columns(3)

            for index, (class_name, count) in enumerate(class_counts.items()):

                color = CLASS_COLORS.get(
                    str(class_name).lower(),
                    CYAN
                )

                with class_columns[index % 3]:

                    st.markdown(f"""
                    <div class="detection-card">

                        <div style="
                            display:flex;
                            align-items:center;
                            justify-content:space-between;
                            gap:8px;">

                            <div class="detection-name">

                                <span style="
                                    display:inline-block;
                                    width:8px;
                                    height:8px;
                                    border-radius:50%;
                                    background:{color};
                                    margin-right:7px;">
                                </span>

                                {class_name}

                            </div>

                            <div style="
                                color:{color};
                                font-size:18px;
                                font-weight:800;">
                                {count}
                            </div>

                        </div>

                        <div class="detection-meta">
                            Detected instances
                        </div>

                    </div>
                    """, unsafe_allow_html=True)


            # =================================================
            # DETAILED TABLE
            # =================================================

            with st.expander("📋 View Detailed Detection Records"):

                display_df = detections_df.copy()

                display_df["Confidence"] = (
                    display_df["Confidence"] * 100
                ).map(lambda x: f"{x:.2f}%")

                st.dataframe(
                    display_df,
                    use_container_width=True,
                    hide_index=True,
                )


            # =================================================
            # CLASS DISTRIBUTION
            # =================================================

            with st.expander("📈 View Class Distribution"):

                chart_data = (
                    detections_df["Class"]
                    .value_counts()
                    .rename_axis("Damage Category")
                    .reset_index(name="Count")
                )

                st.bar_chart(
                    chart_data,
                    x="Damage Category",
                    y="Count",
                    color="#FF8A32",
                )


        else:

            st.markdown("""
            <div style="
                text-align:center;
                padding:30px 20px;
                background:rgba(54,197,217,0.06);
                border:1px solid rgba(54,197,217,0.20);
                border-radius:15px;">

                <div style="font-size:34px;">✅</div>

                <div style="
                    color:#8DE5EF;
                    font-size:16px;
                    font-weight:800;
                    margin-top:10px;">
                    No Damage Detected
                </div>

                <div style="
                    color:#A9B8C9;
                    font-size:11px;
                    margin-top:7px;">
                    The model did not identify any road damage
                    above the selected confidence threshold.
                </div>

            </div>
            """, unsafe_allow_html=True)


    except Exception as e:

        st.error(f"Image processing failed: {e}")


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    <div class="footer-brand">
        🛣️ RoadCare <span>AI</span>
    </div>

    <div>
        AI-Powered Road Damage Detection System
    </div>

    <div class="footer-subtitle">
        Powered by YOLOv26s · Intelligent Road Inspection
    </div>

</div>
""", unsafe_allow_html=True)
