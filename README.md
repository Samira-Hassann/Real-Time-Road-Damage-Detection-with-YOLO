# 🛣️ Real-Time Road Damage Detection with YOLO

[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://real-time-road-damage-detection-with-yolo.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/Samira-Hassann/Real-Time-Road-Damage-Detection-with-YOLO)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle)](https://www.kaggle.com/code/samoura/real-time-road-damage-detection-with-yolo)
[![Google Drive](https://img.shields.io/badge/Google%20Drive-Model%20Weights-4285F4?logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1qt7yJDpeqzeqKSrYaDl3XY-iKWP7U5bm/view?usp=sharing)

An end-to-end **Road Damage Detection System** built using **Ultralytics YOLO** and deployed with **Streamlit**.

The system detects and localizes different types of pavement damage, including cracks, potholes, and other road surface defects, through an interactive web application.

---

## 📌 Project Overview

This project focuses on developing a real-time road damage detection system using deep learning and object detection techniques.

The workflow covers:

- Exploratory Data Analysis (EDA).
- Dataset inspection and annotation analysis.
- Training and fine-tuning multiple YOLO architectures.
- Comparative model evaluation and benchmarking.
- Selecting the best-performing model for deployment.
- Building an interactive Streamlit application.

## 🔗 Project Resources

| Resource | Link |
|---|---|
| 🌐 Live Demo | [Streamlit Application](https://real-time-road-damage-detection-with-yolo.streamlit.app/) |
| 💻 Source Code | [GitHub Repository](https://github.com/Samira-Hassann/Real-Time-Road-Damage-Detection-with-YOLO) |
| 📓 Notebook | [Kaggle Notebook](https://www.kaggle.com/code/samoura/real-time-road-damage-detection-with-yolo) |
| 📦 Trained Weights | [Download YOLOv26s — best.pt](https://drive.google.com/file/d/1qt7yJDpeqzeqKSrYaDl3XY-iKWP7U5bm/view?usp=sharing) |

---

## 📊 Dataset & Exploratory Data Analysis

The project uses the **Road Damage Dataset** from Roboflow.

**Dataset:** [Road Damage — Roboflow Universe](https://universe.roboflow.com/s-workspace-skg8y/road-damage-l1ju7-10hlr/dataset/1)

### Dataset Information

- **Total Images:** 6,757
- **Image Resolution:** 640 × 640
- **Training Set:** 4,930 images
- **Validation Set:** 1,146 images
- **Test Set:** 681 images
- **Training Annotations:** 15,024 objects

### Detection Classes

The dataset contains seven road damage categories:

| Class | Description |
|---|---|
| `alligator` | Alligator cracking |
| `block` | Block cracking |
| `crack` | General road cracks |
| `edge` | Edge cracking |
| `longitudinal` | Longitudinal cracks |
| `pothole` | Potholes |
| `transverse` | Transverse cracks |

### EDA & Dataset Analysis

The exploratory analysis included:

- Inspecting image counts and dimensions across all dataset splits.
- Analyzing class distribution and annotation frequencies.
- Identifying class imbalance, particularly the limited `edge` samples.
- Examining bounding-box width, height, and aspect-ratio distributions.
- Visualizing sample images with their ground-truth annotations.
- Investigating dataset annotation inconsistencies, including mixed segmentation and detection annotation rows.

---

## 🧪 Model Training & Benchmarking

Four YOLO architectures were fine-tuned and evaluated using a **Tesla T4 GPU** with the Ultralytics framework.

---

## 🏆 Model Performance Comparison

The following table presents the final test-set evaluation results.

| Model | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | Inference (ms) | FPS |
|:---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 52.90% | 49.75% | 51.28% | 51.34% | 30.63% | 4.62 | **144.73** |
| YOLOv12n | 53.69% | 52.49% | 53.08% | 52.62% | 31.37% | 6.87 | 107.60 |
| YOLOv26n | **63.93%** | 52.92% | 57.91% | 58.34% | 36.41% | 4.72 | 144.47 |
| **YOLOv26s** | 63.50% | **58.10%** | **60.68%** | **60.42%** | **38.03%** | 14.95 | 59.13 |

### ⭐ Selected Model: YOLOv26s

**YOLOv26s** was selected as the final production model based on its overall detection performance.

Key results:

- **Precision:** 63.50%
- **Recall:** 58.10%
- **F1-Score:** 60.68%
- **mAP@50:** 60.42%
- **mAP@50-95:** 38.03%
- **Inference Time:** 14.95 ms
- **FPS:** 59.13
- **Model Size:** 19.38 MB

### Class-Level Performance

The selected model demonstrated strong performance across several damage categories:

| Class | mAP@50 | Recall |
|:---|---:|---:|
| `crack` | 88.4% | 92.5% |
| `block` | 80.3% | — |
| `pothole` | 68.1% | — |

YOLOv26s achieved the highest overall mAP@50, mAP@50-95, Recall, and F1-Score among the evaluated models.

---

## 🚀 Web Application Deployment

The final YOLOv26s model was integrated into an interactive **Streamlit** web application.

### Application Features

- Upload road images for damage detection.
- Adjustable detection confidence threshold.
- Adjustable IoU threshold for Non-Maximum Suppression (NMS).
- Visual comparison between original and annotated images.
- Bounding-box visualization with predicted damage classes.
- Detection summary showing the number of detected objects per class.
- Integration with the fine-tuned YOLOv26s model.

### Live Demo

🌐 **[Try the Road Damage Detection Application](https://real-time-road-damage-detection-with-yolo.streamlit.app/)**

---

## 🛠️ Technologies & Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLO |
| Computer Vision | OpenCV |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Dataset Platform | Roboflow |
| Training Environment | Kaggle Notebooks |
| GPU | NVIDIA Tesla T4 |
| Deployment | Streamlit |
| Model Format | PyTorch (`.pt`) |

---

## 📂 Project Structure

```text
Real-Time-Road-Damage-Detection-with-YOLO/
│
├── app.py                  # Streamlit application
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

---

## 💻 Installation & Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Samira-Hassann/Real-Time-Road-Damage-Detection-with-YOLO.git

cd Real-Time-Road-Damage-Detection-with-YOLO
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

> **Note:** Download the trained `best.pt` weights from the Google Drive link above and make sure the application is configured to load the correct model path.

---

## 🔮 Future Improvements

- Improve detection performance on underrepresented damage classes.
- Expand the dataset with more diverse road conditions and environments.
- Optimize inference speed for edge devices.
- Extend the application to support real-time video and camera-based detection.
- Explore model quantization and deployment optimization.

---

## 👩‍💻 Author

**Samira Hassan Ahmed**

- 💻 [GitHub](https://github.com/Samira-Hassann)
- 💼 [LinkedIn](https://www.linkedin.com/in/samira-hassan-00699a219/)

---

⭐ If you find this project useful, feel free to star the repository!
