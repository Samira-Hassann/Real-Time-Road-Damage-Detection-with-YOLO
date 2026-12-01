
import os
import html
import cv2
import gdown
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image
from ultralytics import YOLO


# =========================================================
# 1. PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="RoadCare AI | Road Damage Detection",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CONFIGURATION
# =========================================================

MODEL_FILE_ID = "1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5"
MODEL_PATH = "best.pt"

CLASS_COLORS = {
    "alligator": "#F97316",
    "block": "#EAB308",
    "crack": "#FB7185",
    "edge": "#A78BFA",
    "longitudinal": "#38BDF8",
    "pothole": "#EF4444",
    "transverse": "#2DD4BF",
}

DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45
DEFAULT_IMAGE_SIZE = 640


# =========================================================
# 3. GLOBAL CSS
# =========================================================

st.html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --navy: #101C2C;
    --slate: #1C3045;
    --orange: #FF8A32;
    --cyan: #36C5D9;
    --white: #F1F5F9;
    --muted: #A9B8C9;
    --border: rgba(148, 180, 205, 0.20);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(54, 197, 217, 0.10),
            transparent 28%
        ),
        radial-gradient(
            circle at 90% 15%,
            rgba(255, 138, 50, 0.09),
            transparent 25%
        ),
        linear-gradient(135deg, #101C2C 0%, #14283B 55%, #101F31 100%);
    color: #F1F5F9;
}

/* Main container */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Hide Streamlit default header */

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #172B40 0%,
        #132438 100%
    );
    border-right: 1px solid rgba(54, 197, 217, 0.16);
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

/* Text */

h1, h2, h3, p, label {
    color: #F1F5F9;
}

[data-testid="stMarkdownContainer"] p {
    color: #C5D2DF;
}

/* Sidebar widgets */

section[data-testid="stSidebar"] label {
    color: #DCE7F1 !important;
    font-weight: 600;
}

div[data-baseweb="slider"] div[role="slider"] {
    background-color: #36C5D9;
    border-color: #36C5D9;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: rgba(28, 48, 69, 0.55);
    border: 1px dashed rgba(54, 197, 217, 0.55);
    border-radius: 18px;
    padding: 14px;
}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(16, 28, 44, 0.50);
    border: none;
    border-radius: 14px;
}

[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(90deg, #36C5D9, #269DBB);
    color: #102335;
    border: none;
    border-radius: 9px;
    font-weight: 800;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(100deg, #FF8A32, #FFB15B);
    color: #172638;
    border: none;
    border-radius: 11px;
    padding: 0.65rem 1.2rem;
    font-weight: 800;
    transition: 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #FFB15B, #FFD08A);
    color: #172638;
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(255, 138, 50, 0.22);
}

/* Metrics */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        rgba(36, 65, 88, 0.85),
        rgba(25, 46, 67, 0.85)
    );
    border: 1px solid rgba(54, 197, 217, 0.20);
    padding: 18px;
    border-radius: 16px;
}

[data-testid="stMetricLabel"] {
    color: #A9B8C9 !important;
}

[data-testid="stMetricValue"] {
    color: #F1F5F9 !important;
}

/* Dataframe */

[data-testid="stDataFrame"] {
    border: 1px solid rgba(54, 197, 217, 0.22);
    border-radius: 13px;
    overflow: hidden;
}

/* Tabs */

button[data-baseweb="tab"] {
    color: #A9B8C9;
    font-weight: 700;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #36C5D9;
}

/* Alerts */

.stAlert {
    border-radius: 12px;
}

/* Divider */

hr {
    border-color: rgba(148, 180, 205, 0.18);
}

/* Images */

[data-testid="stImage"] img {
    border-radius: 14px;
}

/* Download button */

.stDownloadButton > button {
    background: linear-gradient(100deg, #36C5D9, #55DCE8);
    color: #102335;
    border: none;
    border-radius: 11px;
    font-weight: 800;
}

.stDownloadButton > button:hover {
    background: linear-gradient(100deg, #55DCE8, #8CEAF0);
    color: #102335;
}

</style>
""")


# =========================================================
# 4. DOWNLOAD MODEL
# =========================================================

def download_weights_from_drive(file_id, output_path):

    if os.path.exists(output_path) and os.path.getsize(output_path) > 1000000:
        return True

    try:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        with st.spinner("Downloading RoadCare AI model..."):

            url = f"https://drive.google.com/uc?id={file_id}"

            downloaded_file = gdown.download(
                url,
                output_path,
                quiet=False,
                fuzzy=True
            )

        if (
            downloaded_file
            and os.path.exists(output_path)
            and os.path.getsize(output_path) > 1000000
        ):
            return True

        return False

    except Exception as e:
        st.error(f"Model download failed: {e}")
        return False


# =========================================================
# 5. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model(model_path):

    model = YOLO(model_path)

    return model


# =========================================================
# 6. SIDEBAR BRANDING
# =========================================================

st.sidebar.html("""
<div style="
    padding: 8px 4px 24px 4px;
    text-align: center;
">

    <div style="
        width: 66px;
        height: 66px;
        margin: 0 auto 14px auto;
        border-radius: 20px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 34px;
        background: linear-gradient(135deg, #36C5D9, #FF8A32);
        box-shadow: 0 8px 25px rgba(54,197,217,0.20);
    ">
        🛣️
    </div>

    <div style="
        font-size: 25px;
        font-weight: 900;
        letter-spacing: -1px;
        color: #F1F5F9;
    ">
        RoadCare <span style="color:#36C5D9;">AI</span>
    </div>

    <div style="
        margin-top: 7px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        color: #A9B8C9;
    ">
        DETECT • ANALYZE • PROTECT
    </div>

</div>
""")

st.sidebar.html("""
<div style="
    background: linear-gradient(135deg, #203B53, #1A3046);
    border: 1px solid rgba(54,197,217,0.22);
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 20px;
">

    <div style="
        color:#36C5D9;
        font-size:11px;
        font-weight:800;
        letter-spacing:1px;
        margin-bottom:8px;
    ">
        MODEL INFORMATION
    </div>

    <div style="
        color:#F1F5F9;
        font-size:15px;
        font-weight:800;
    ">
        YOLOv26s
    </div>

    <div style="
        color:#A9B8C9;
        font-size:12px;
        margin-top:5px;
    ">
        Road Damage Detection
    </div>

    <div style="
        margin-top:12px;
        padding-top:10px;
        border-top:1px solid rgba(169,184,201,0.15);
        color:#A9B8C9;
        font-size:11px;
    ">
        7 Damage Categories
    </div>

</div>
""")

st.sidebar.markdown("### ⚙️ Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=DEFAULT_CONFIDENCE,
    step=0.05,
    help="Minimum confidence required for a detection."
)

iou = st.sidebar.slider(
    "IoU Threshold",
    min_value=0.10,
    max_value=0.90,
    value=DEFAULT_IOU,
    step=0.05,
    help="Intersection over Union threshold for NMS."
)

image_size = st.sidebar.select_slider(
    "Image Size",
    options=[320, 480, 640, 800, 960, 1280],
    value=DEFAULT_IMAGE_SIZE
)

st.sidebar.divider()

st.sidebar.markdown("### 🎯 Supported Damage Classes")

for class_name, color in CLASS_COLORS.items():

    safe_name = html.escape(class_name.title())

    st.sidebar.html(f"""
    <div style="
        display:flex;
        align-items:center;
        gap:10px;
        padding:7px 2px;
    ">

        <div style="
            width:10px;
            height:10px;
            border-radius:50%;
            background:{color};
            box-shadow:0 0 10px {color}66;
        "></div>

        <span style="
            color:#DCE7F1;
            font-size:13px;
            font-weight:600;
        ">
            {safe_name}
        </span>

    </div>
    """)

st.sidebar.divider()

st.sidebar.html("""
<div style="
    text-align:center;
    color:#8298AD;
    font-size:11px;
    padding:8px 0;
">
    ROADCARE AI • POWERED BY YOLO
</div>
""")


# =========================================================
# 7. MAIN HERO SECTION
# =========================================================

st.html("""
<div style="
    position:relative;
    overflow:hidden;
    padding:34px 36px;
    border-radius:24px;
    margin-bottom:28px;
    background:
        radial-gradient(circle at 90% 10%,
            rgba(54,197,217,0.20), transparent 35%),
        linear-gradient(120deg, #203B53, #172D43);
    border:1px solid rgba(54,197,217,0.22);
    box-shadow:0 15px 40px rgba(5,15,28,0.18);
">

    <div style="
        color:#36C5D9;
        font-size:11px;
        font-weight:900;
        letter-spacing:2px;
        margin-bottom:12px;
    ">
        INTELLIGENT ROAD MONITORING SYSTEM
    </div>

    <div style="
        font-size:clamp(28px, 4vw, 42px);
        font-weight:900;
        line-height:1.2;
        letter-spacing:-1.5px;
        color:#F1F5F9;
        margin-bottom:13px;
    ">
        Road Damage
        <span style="
            background:linear-gradient(90deg, #36C5D9, #FFAA55);
            -webkit-background-clip:text;
            -webkit-text-fill-color:transparent;
        ">
            Detection
        </span>
    </div>

    <div style="
        max-width:680px;
        color:#B8C8D8;
        font-size:14px;
        line-height:1.8;
    ">
        Analyze road images using AI and automatically identify
        different types of road damage with bounding boxes
        and confidence scores.
    </div>

    <div style="
        display:flex;
        flex-wrap:wrap;
        gap:9px;
        margin-top:22px;
    ">

        <span style="
            padding:7px 13px;
            border-radius:20px;
            background:rgba(54,197,217,0.13);
            border:1px solid rgba(54,197,217,0.25);
            color:#67DCE8;
            font-size:11px;
            font-weight:800;
        ">
            YOLOv26s
        </span>

        <span style="
            padding:7px 13px;
            border-radius:20px;
            background:rgba(255,138,50,0.13);
            border:1px solid rgba(255,138,50,0.25);
            color:#FFB16F;
            font-size:11px;
            font-weight:800;
        ">
            REAL-TIME AI
        </span>

        <span style="
            padding:7px 13px;
            border-radius:20px;
            background:rgba(167,139,250,0.13);
            border:1px solid rgba(167,139,250,0.25);
            color:#C4B5FD;
            font-size:11px;
            font-weight:800;
        ">
            7 DAMAGE CLASSES
        </span>

    </div>

</div>
""")


# =========================================================
# 8. MODEL INITIALIZATION
# =========================================================

if not download_weights_from_drive(MODEL_FILE_ID, MODEL_PATH):

    st.error(
        "Unable to download the model weights. "
        "Please check the Google Drive file permissions."
    )

    st.stop()


try:

    model = load_model(MODEL_PATH)

except Exception as e:

    st.error(f"Failed to load YOLO model: {e}")
    st.stop()


# =========================================================
# 9. UPLOAD SECTION
# =========================================================

st.html("""
<div style="margin-bottom:14px;">

    <div style="
        color:#36C5D9;
        font-size:11px;
        font-weight:900;
        letter-spacing:1.7px;
        margin-bottom:7px;
    ">
        IMAGE INPUT
    </div>

    <div style="
        color:#F1F5F9;
        font-size:23px;
        font-weight:850;
    ">
        Upload Road Image
    </div>

    <div style="
        color:#A9B8C9;
        font-size:13px;
        margin-top:6px;
    ">
        Choose an image to start detecting road damage.
    </div>

</div>
""")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed"
)


# =========================================================
# 10. EMPTY STATE
# =========================================================

if uploaded_file is None:

    st.html("""
    <div style="
        margin-top:20px;
        padding:48px 20px;
        text-align:center;
        border-radius:20px;
        background:linear-gradient(
            145deg,
            rgba(32,59,83,0.65),
            rgba(23,45,67,0.65)
        );
        border:1px dashed rgba(54,197,217,0.35);
    ">

        <div style="
            font-size:48px;
            margin-bottom:15px;
        ">
            📷
        </div>

        <div style="
            color:#F1F5F9;
            font-size:19px;
            font-weight:800;
            margin-bottom:9px;
        ">
            Ready to Analyze
        </div>

        <div style="
            color:#A9B8C9;
            font-size:13px;
            line-height:1.7;
        ">
            Upload a road image above and let RoadCare AI
            identify potential road damage.
        </div>

    </div>
    """)


# =========================================================
# 11. IMAGE PROCESSING
# =========================================================

else:

    try:

        image = Image.open(uploaded_file).convert("RGB")
        img_array = np.array(image)

        st.divider()

        st.html("""
        <div style="margin-bottom:16px;">

            <div style="
                color:#36C5D9;
                font-size:11px;
                font-weight:900;
                letter-spacing:1.7px;
                margin-bottom:7px;
            ">
                ANALYSIS WORKSPACE
            </div>

            <div style="
                color:#F1F5F9;
                font-size:23px;
                font-weight:850;
            ">
                Detection Results
            </div>

        </div>
        """)

        # -------------------------------------------------
        # Original image
        # -------------------------------------------------

        with st.spinner("Analyzing road image..."):

            results = model.predict(
                source=img_array,
                conf=confidence,
                iou=iou,
                imgsz=image_size,
                verbose=False
            )

        result = results[0]

        # -------------------------------------------------
        # Annotated image
        # -------------------------------------------------

        annotated_image = result.plot()

        annotated_image = cv2.cvtColor(
            annotated_image,
            cv2.COLOR_BGR2RGB
        )

        # -------------------------------------------------
        # Extract detections
        # -------------------------------------------------

        detections = []

        if result.boxes is not None and len(result.boxes) > 0:

            boxes = result.boxes

            for box in boxes:

                class_id = int(box.cls[0].item())
                class_name = result.names[class_id]

                score = float(box.conf[0].item())

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "Damage Type": str(class_name).title(),
                    "Confidence": score,
                    "X1": round(x1, 1),
                    "Y1": round(y1, 1),
                    "X2": round(x2, 1),
                    "Y2": round(y2, 1),
                })

        # -------------------------------------------------
        # Metrics
        # -------------------------------------------------

        total_detections = len(detections)

        unique_classes = len(
            set(item["Damage Type"] for item in detections)
        )

        average_confidence = (
            np.mean([item["Confidence"] for item in detections])
            if total_detections > 0
            else 0
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Total Detections",
                total_detections
            )

        with col2:
            st.metric(
                "Damage Categories",
                unique_classes
            )

        with col3:
            st.metric(
                "Average Confidence",
                f"{average_confidence:.1%}"
            )

        st.write("")

        # -------------------------------------------------
        # Image comparison
        # -------------------------------------------------

        tab1, tab2 = st.tabs([
            "🔍 Detection Result",
            "🖼️ Original Image"
        ])

        with tab1:

            st.image(
                annotated_image,
                caption="RoadCare AI — Detected Road Damage",
                use_container_width=True
            )

            image_bytes = Image.fromarray(
                annotated_image
            )

            import io

            buffer = io.BytesIO()

            image_bytes.save(
                buffer,
                format="PNG"
            )

            st.download_button(
                label="⬇️ Download Detection Image",
                data=buffer.getvalue(),
                file_name="roadcare_detection.png",
                mime="image/png",
                use_container_width=True
            )

        with tab2:

            st.image(
                image,
                caption="Original Uploaded Image",
                use_container_width=True
            )

        # -------------------------------------------------
        # Detection details
        # -------------------------------------------------

        st.divider()

        st.html("""
        <div style="margin-bottom:14px;">

            <div style="
                color:#36C5D9;
                font-size:11px;
                font-weight:900;
                letter-spacing:1.7px;
                margin-bottom:7px;
            ">
                ANALYSIS DETAILS
            </div>

            <div style="
                color:#F1F5F9;
                font-size:22px;
                font-weight:850;
            ">
                Detection Summary
            </div>

        </div>
        """)

        if total_detections > 0:

            df = pd.DataFrame(detections)

            display_df = df.copy()

            display_df["Confidence"] = display_df[
                "Confidence"
            ].apply(lambda x: f"{x:.2%}")

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            # ---------------------------------------------
            # Class distribution
            # ---------------------------------------------

            st.write("#### Damage Distribution")

            class_counts = (
                df["Damage Type"]
                .value_counts()
                .rename_axis("Damage Type")
                .reset_index(name="Count")
            )

            st.bar_chart(
                class_counts.set_index("Damage Type"),
                use_container_width=True
            )

            # ---------------------------------------------
            # CSV download
            # ---------------------------------------------

            csv_data = df.to_csv(index=False).encode("utf-8-sig")

            st.download_button(
                label="⬇️ Download Detection Report (CSV)",
                data=csv_data,
                file_name="roadcare_detection_report.csv",
                mime="text/csv"
            )

        else:

            st.html("""
            <div style="
                padding:25px;
                border-radius:15px;
                background:rgba(54,197,217,0.08);
                border:1px solid rgba(54,197,217,0.20);
                text-align:center;
            ">

                <div style="
                    font-size:30px;
                    margin-bottom:10px;
                ">
                    ✅
                </div>

                <div style="
                    color:#F1F5F9;
                    font-size:16px;
                    font-weight:800;
                    margin-bottom:6px;
                ">
                    No Damage Detected
                </div>

                <div style="
                    color:#A9B8C9;
                    font-size:13px;
                ">
                    The model did not detect road damage
                    above the selected confidence threshold.
                </div>

            </div>
            """)

    except Exception as e:

        st.error(f"An error occurred during image processing: {e}")


# =========================================================
# 12. FOOTER
# =========================================================

st.html("""
<div style="
    margin-top:55px;
    padding:20px 10px;
    text-align:center;
    border-top:1px solid rgba(148,180,205,0.18);
">

    <div style="
        color:#F1F5F9;
        font-size:14px;
        font-weight:850;
    ">
        RoadCare <span style="color:#36C5D9;">AI</span>
    </div>

    <div style="
        color:#8298AD;
        font-size:11px;
        margin-top:7px;
        letter-spacing:0.5px;
    ">
        Intelligent Road Damage Detection System
    </div>

    <div style="
        color:#60788F;
        font-size:10px;
        margin-top:10px;
    ">
        Powered by YOLO • Built with Streamlit
    </div>

</div>
""")
