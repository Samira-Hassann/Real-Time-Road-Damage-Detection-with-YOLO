
import os
import base64

import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image, ImageOps
from ultralytics import YOLO


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="RoadCare AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
DRIVE_FILE_ID = "1qt7yJDpeqzeqKSrYaDl3XY-iKWP7U5bm"
WEIGHTS_PATH = "best.pt"

CLASS_INFO = {
    "alligator": (
        "Alligator Cracking",
        "Network of interconnected cracks forming a pattern similar to alligator skin.",
    ),
    "block": (
        "Block Cracking",
        "Large interconnected rectangular cracks across the pavement surface.",
    ),
    "crack": (
        "Road Cracking",
        "Visible cracks indicating possible pavement deterioration.",
    ),
    "edge": (
        "Edge Cracking",
        "Cracks appearing along the edges of the pavement.",
    ),
    "longitudinal": (
        "Longitudinal Cracking",
        "Cracks running parallel to the road centerline.",
    ),
    "pothole": (
        "Pothole",
        "Depressions or holes in the road surface that may affect driving safety.",
    ),
    "transverse": (
        "Transverse Cracking",
        "Cracks extending across the pavement perpendicular to the road centerline.",
    ),
}


# ---------------------------------------------------------
# Road SVG Illustration
# ---------------------------------------------------------
ROAD_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 210">
<defs>
    <linearGradient id="road" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#A78BFA"/>
        <stop offset=".5" stop-color="#7C3AED"/>
        <stop offset="1" stop-color="#4C1D95"/>
    </linearGradient>
    <linearGradient id="line" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#FFFFFF"/>
        <stop offset="1" stop-color="#F9A8D4"/>
    </linearGradient>
    <radialGradient id="glow">
        <stop offset="0" stop-color="#C084FC" stop-opacity=".35"/>
        <stop offset="1" stop-color="#C084FC" stop-opacity="0"/>
    </radialGradient>
</defs>

<ellipse cx="130" cy="185" rx="115" ry="22" fill="url(#glow)"/>

<path d="M92 15 L168 15 L239 190 L21 190 Z"
      fill="url(#road)" stroke="#C4B5FD" stroke-width="2"/>

<path d="M124 25 L136 25 L143 55 L117 55 Z"
      fill="url(#line)"/>
<path d="M111 78 L149 78 L158 110 L102 110 Z"
      fill="url(#line)"/>
<path d="M91 137 L169 137 L183 174 L77 174 Z"
      fill="url(#line)"/>

<path d="M92 15 L21 190" stroke="#E9D5FF"
      stroke-width="3" opacity=".8"/>
<path d="M168 15 L239 190" stroke="#E9D5FF"
      stroke-width="3" opacity=".8"/>

<g fill="none" stroke="#FBCFE8" stroke-width="3"
   stroke-linecap="round">
    <path d="M53 120 L65 110 L59 101 L73 92"/>
    <path d="M195 91 L184 103 L193 114 L181 125"/>
    <path d="M80 159 L92 151 L87 144"/>
</g>

<circle cx="130" cy="12" r="5" fill="#F9A8D4"/>
<circle cx="18" cy="185" r="4" fill="#C084FC"/>
<circle cx="242" cy="185" r="4" fill="#C084FC"/>
</svg>
"""


# ---------------------------------------------------------
# Model Download & Loading
# ---------------------------------------------------------
def download_weights_from_drive(file_id: str, output_path: str) -> str:

    if (
        os.path.exists(output_path)
        and os.path.getsize(output_path) > 1_000_000
    ):
        with open(output_path, "rb") as f:
            header = f.read(32)

        if b"<html" not in header.lower() and b"<!doctype" not in header.lower():
            return output_path

        os.remove(output_path)

    with st.spinner("Downloading YOLOv26s model weights..."):

        downloaded = gdown.download(
            id=file_id,
            output=output_path,
            quiet=False,
        )

    if (
        not downloaded
        or not os.path.exists(output_path)
        or os.path.getsize(output_path) < 1_000_000
    ):
        raise RuntimeError(
            "Failed to download model weights. "
            "Make sure Google Drive sharing is set to Anyone with the link."
        )

    with open(output_path, "rb") as f:
        header = f.read(32)

    if b"<html" in header.lower() or b"<!doctype" in header.lower():
        os.remove(output_path)
        raise RuntimeError(
            "Google Drive returned an HTML page instead of the model file."
        )

    return output_path


@st.cache_resource(show_spinner="Loading YOLOv26s model...")
def load_model():

    resolved_path = download_weights_from_drive(
        DRIVE_FILE_ID,
        WEIGHTS_PATH,
    )

    return YOLO(resolved_path)


try:
    model = load_model()

except Exception as exc:
    st.error(f"Model initialization error: {exc}")
    st.stop()


# ---------------------------------------------------------
# Global Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>

    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    :root, .stApp {
        color-scheme: light;
    }

    .stApp {
        background: linear-gradient(
            180deg,
            #FAF5FF 0%,
            #FFFFFF 55%,
            #FAF5FF 100%
        );
        color: #3B0764;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Sidebar */

    section[data-testid="stSidebar"] {
        background: #F5EBFF !important;
        border-right: 1px solid #E9D5FF !important;
    }

    section[data-testid="stSidebar"] * {
        color: #3B0764;
    }

    section[data-testid="stSidebar"] hr {
        border-color: #E9D5FF !important;
    }

    /* Hero */

    .rc-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 25px;

        background: linear-gradient(
            120deg,
            #F3E8FF 0%,
            #FAF5FF 48%,
            #FCE7F3 100%
        );

        border: 1px solid #E9D5FF;
        border-radius: 24px;
        padding: 28px 34px;
        margin-bottom: 24px;

        box-shadow: 0 14px 32px rgba(124, 58, 237, 0.13);
    }

    .rc-tag {
        display: inline-block;
        background: #FCE7F3;
        color: #7E22CE !important;
        border: 1px solid #F9A8D4;
        padding: 5px 13px;
        border-radius: 999px;
        font-size: .74rem;
        font-weight: 800;
        letter-spacing: .06em;
        margin-bottom: 11px;
    }

    .rc-hero h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 800;
        color: #3B0764 !important;
        line-height: 1.15;
    }

    .rc-hero h1 span {
        background: linear-gradient(90deg, #7C3AED, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .rc-hero p {
        color: #4C1D95 !important;
        font-size: .94rem;
        max-width: 690px;
        line-height: 1.7;
        margin: 10px 0 0;
    }

    .road-svg-wrap {
        flex-shrink: 0;
        width: 205px;
        height: 175px;
        display: flex;
        justify-content: center;
        align-items: center;

        background: radial-gradient(
            circle at center,
            #FFFFFF 0%,
            #F3E8FF 100%
        );

        border: 1px solid #DDD6FE;
        border-radius: 25px;

        box-shadow: 0 12px 28px rgba(124, 58, 237, .17);
    }

    .road-svg-wrap img {
        animation: road-float 4s ease-in-out infinite;
    }

    @keyframes road-float {
        50% { transform: translateY(-6px); }
    }

    /* Cards */

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #E9D5FF !important;
        border-radius: 18px !important;
        background: #FFFFFF;
    }

    .rc-info {
        background: #FAF5FF;
        border: 1px solid #E9D5FF;
        border-radius: 13px;
        padding: 15px;
        color: #4C1D95 !important;
        line-height: 1.6;
    }

    /* Metrics */

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
        border-radius: 17px;
        padding: 16px 19px;
        box-shadow: 0 5px 15px rgba(124, 58, 237, .06);
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label p {
        color: #6D28D9 !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #3B0764 !important;
        font-weight: 800 !important;
    }

    /* Result box */

    .res-box {
        background: linear-gradient(110deg, #FAF5FF, #FCE7F3);
        border: 1px solid #E9D5FF;
        border-radius: 15px;
        padding: 17px;
        margin-bottom: 14px;
    }

    .res-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #3B0764 !important;
        margin: 0;
    }

    .res-conf {
        color: #7C3AED !important;
        font-size: 1rem;
        font-weight: 800;
        margin-top: 6px;
    }

    .res-desc {
        color: #4C1D95 !important;
        font-size: .88rem;
        line-height: 1.65;
        margin-bottom: 15px;
    }

    .tag-warn {
        display: inline-block;
        background: rgba(248, 113, 113, .14);
        color: #BE185D !important;
        border: 1px solid #F9A8D4;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: .76rem;
        font-weight: 800;
    }

    .tag-ok {
        display: inline-block;
        background: rgba(34, 197, 94, .12);
        color: #15803D !important;
        border: 1px solid #86EFAC;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: .76rem;
        font-weight: 800;
    }

    /* Detection probability bars */

    .p-row {
        margin-bottom: 13px;
    }

    .p-head {
        display: flex;
        justify-content: space-between;
        color: #3B0764 !important;
        font-size: .85rem;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .p-track {
        height: 9px;
        width: 100%;
        background: #F3E8FF;
        border-radius: 999px;
        overflow: hidden;
    }

    .p-fill {
        height: 100%;
        background: linear-gradient(90deg, #7C3AED, #EC4899);
        border-radius: 999px;
    }

    /* Tables */

    .rc-table {
        overflow-x: auto;
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
        border-radius: 16px;
        box-shadow: 0 10px 24px rgba(124, 58, 237, .09);
    }

    .rc-table table {
        width: 100%;
        border-collapse: collapse;
        border: none;
        margin: 0;
    }

    .rc-table th, .rc-table td {
        border: none !important;
        padding: 13px 15px;
        text-align: center;
        white-space: nowrap;
    }

    .rc-table th {
        background: #6D28D9;
        color: #FFFFFF !important;
        font-size: .86rem;
        font-weight: 800;
    }

    .rc-table td {
        color: #3B0764 !important;
        font-size: .87rem;
        font-weight: 500;
        border-top: 1px solid #E9D5FF !important;
    }

    .rc-table tbody tr {
        background: #FFFFFF;
    }

    .rc-table tbody tr:nth-child(even) {
        background: #FAF5FF;
    }

    .rc-table td:first-child,
    .rc-table th:first-child {
        text-align: left;
    }

    /* Upload */

    [data-testid="stFileUploaderDropzone"] {
        background: #FAF5FF !important;
        border: 2px dashed #A855F7 !important;
        border-radius: 15px !important;
    }

    [data-testid="stFileUploader"] * {
        color: #4C1D95 !important;
    }

    [data-testid="stFileUploader"] button {
        background: #FFFFFF !important;
        border: 1px solid #A855F7 !important;
        border-radius: 9px !important;
    }

    /* Sliders */

    div[data-testid="stSlider"] * {
        color: #4C1D95 !important;
    }

    div[data-baseweb="slider"] div[role="slider"] {
        background: #7C3AED !important;
        border-color: #7C3AED !important;
    }

    /* Headings and Text */

    h1, h2, h3, h4, p, li, label {
        color: #3B0764;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #6D28D9 !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    hr {
        border-color: #E9D5FF !important;
    }

    /* Tabs */

    button[data-baseweb="tab"] p {
        color: #4C1D95 !important;
        font-weight: 700;
    }

    button[role="tab"][aria-selected="true"] p {
        color: #7C3AED !important;
    }

    div[data-baseweb="tab-highlight"] {
        background: #7C3AED !important;
    }

    /* Footer */

    .rc-note {
        text-align: center;
        color: #4C1D95 !important;
        font-size: .87rem;
        margin-top: 25px;
        padding: 14px;
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
        border-radius: 13px;
    }

    @media (max-width: 820px) {
        .rc-hero {
            flex-direction: column;
            text-align: center;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:

    st.markdown("### 🛣️ RoadCare AI")

    st.caption("Fine-tuned YOLOv26s Road Damage Detection")

    st.divider()

    st.markdown("**Model Details**")

    st.write("- **Architecture:** YOLOv26s")
    st.write("- **Task:** Object Detection")
    st.write("- **Classes:** 7 Road Damage Types")
    st.write("- **Weights:** best.pt")
    st.write("- **Input:** RGB Road Images")

    st.divider()

    st.markdown("**Detection Classes**")

    for class_name in CLASS_INFO:
        st.write(f"• {class_name.capitalize()}")

    st.divider()

    st.caption(
        "For educational and research demonstration only. "
        "Detection results should be reviewed before making "
        "road maintenance decisions."
    )


# ---------------------------------------------------------
# Hero Header
# ---------------------------------------------------------
st.markdown(
    f"""
    <div class="rc-hero">

        <div>
            <div class="rc-tag">
                YOLOv26s • ROAD DAMAGE DETECTION
            </div>

            <h1>RoadCare <span>AI</span></h1>

            <p>
                Intelligent road surface inspection using deep learning.
                Upload a road image to detect and analyze
                <strong>7 types of pavement defects</strong>
                with bounding boxes and confidence scores.
            </p>
        </div>

        <div class="road-svg-wrap">
            <img
                src="data:image/svg+xml;base64,{base64.b64encode(ROAD_SVG.encode()).decode()}"
                width="190"
                alt="Road illustration"
            >
        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Inference Parameters
# ---------------------------------------------------------
with st.sidebar:

    st.markdown("**Inference Parameters**")

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    iou_threshold = st.slider(
        "IoU Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )

    imgsz = st.select_slider(
        "Image Size (imgsz)",
        options=[416, 512, 640],
        value=640,
    )


# ---------------------------------------------------------
# Image Upload
# ---------------------------------------------------------
left, right = st.columns([1, 1.15], gap="large")

with left:

    with st.container(border=True, key="card_upload"):

        st.subheader("📤 Upload Road Image")

        uploaded_file = st.file_uploader(
            "Choose a road image",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file)
            image = ImageOps.exif_transpose(image).convert("RGB")

            st.image(
                image,
                caption=(
                    f"{uploaded_file.name} • "
                    f"{image.size[0]} × {image.size[1]} px"
                ),
                use_container_width=True,
            )

        else:

            st.markdown(
                """
                <div class="rc-info">
                    <strong>Ready for Inspection</strong><br>
                    Upload a road image to start detecting pavement
                    defects and analyzing road conditions.
                    <br><br>
                    Supported formats: JPG, JPEG, PNG, WEBP
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------
# Detection & Results
# ---------------------------------------------------------
with right:

    with st.container(border=True, key="card_result"):

        st.subheader("🔍 Detection Results")

        if uploaded_file is None:

            st.markdown(
                """
                <div class="rc-info">
                    Detection results will appear here after
                    uploading a road image.
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            try:

                with st.spinner("Analyzing road surface..."):

                    img_array = np.array(image)

                    results = model.predict(
                        source=img_array,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=imgsz,
                        verbose=False,
                    )

                result = results[0]

                plotted_bgr = result.plot()
                plotted_rgb = cv2.cvtColor(
                    plotted_bgr,
                    cv2.COLOR_BGR2RGB,
                )

                st.image(
                    plotted_rgb,
                    caption="YOLOv26s Detection Output",
                    use_container_width=True,
                )

                # -----------------------------------------
                # Detection Statistics
                # -----------------------------------------
                if result.boxes is not None and len(result.boxes) > 0:

                    cls_ids = (
                        result.boxes.cls.cpu()
                        .numpy()
                        .astype(int)
                    )

                    confs = result.boxes.conf.cpu().numpy()

                    xyxy = result.boxes.xyxy.cpu().numpy()

                    names = model.names

                    class_counts = {}
                    detections_rows = []

                    for idx, (cls_id, conf_val, box) in enumerate(
                        zip(cls_ids, confs, xyxy),
                        start=1,
                    ):

                        label = names.get(cls_id, str(cls_id))

                        class_counts[label] = (
                            class_counts.get(label, 0) + 1
                        )

                        detections_rows.append({
                            "#": idx,
                            "Damage Type": label.capitalize(),
                            "Confidence": f"{conf_val:.2%}",
                            "X1": int(box[0]),
                            "Y1": int(box[1]),
                            "X2": int(box[2]),
                            "Y2": int(box[3]),
                        })

                    st.divider()

                    st.markdown("**Detection Overview**")

                    m1, m2, m3 = st.columns(3)

                    m1.metric(
                        "Total Detections",
                        len(detections_rows),
                    )

                    m2.metric(
                        "Damage Types",
                        len(class_counts),
                    )

                    m3.metric(
                        "Avg. Confidence",
                        f"{np.mean(confs) * 100:.1f}%",
                    )

                    st.markdown("**Detected Damage Categories**")

                    for class_name, count in class_counts.items():

                        st.markdown(
                            f"""
                            <div class="p-row">
                                <div class="p-head">
                                    <span>{class_name.capitalize()}</span>
                                    <span>{count} detection(s)</span>
                                </div>
                                <div class="p-track">
                                    <div class="p-fill"
                                        style="width:{
                                            count / len(detections_rows) * 100
                                        }%;">
                                    </div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown("**Detection Details**")

                    detection_df = pd.DataFrame(detections_rows)

                    table_html = (
                        '<div class="rc-table"><table>'
                        "<thead><tr>"
                        + "".join(
                            f"<th>{col}</th>"
                            for col in detection_df.columns
                        )
                        + "</tr></thead><tbody>"
                    )

                    for row in detection_df.to_dict("records"):

                        table_html += "<tr>"

                        for value in row.values():
                            table_html += f"<td>{value}</td>"

                        table_html += "</tr>"

                    table_html += "</tbody></table></div>"

                    st.markdown(
                        table_html,
                        unsafe_allow_html=True,
                    )

                else:

                    st.markdown(
                        """
                        <div class="rc-info">
                            <strong>No Road Damage Detected</strong><br>
                            No damage was detected above the current
                            confidence threshold. Try lowering the
                            confidence threshold to inspect more detections.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            except Exception as exc:

                st.error(f"Detection error: {exc}")


# ---------------------------------------------------------
# Road Damage Classes Information
# ---------------------------------------------------------
st.divider()

st.markdown("## Road Damage Categories")

st.caption(
    "The model is trained to recognize seven different "
    "types of pavement defects."
)

class_columns = st.columns(4, gap="medium")

for i, (class_name, info) in enumerate(CLASS_INFO.items()):

    title, description = info

    with class_columns[i % 4]:

        with st.container(border=True):

            st.markdown(
                f"**{title}**"
            )

            st.caption(description)


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown(
    """
    <div class="rc-note">
        <strong>RoadCare AI</strong><br>
        Intelligent Road Damage Detection powered by YOLOv26s.
        <br>
        For educational and research demonstration purposes.
    </div>
    """,
    unsafe_allow_html=True,
)
