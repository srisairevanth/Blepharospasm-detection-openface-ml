# Automated Detection of Blepharospasm Using Temporal Analysis of Facial Action Units and Eye Aspect Ratio

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-orange)](https://colab.research.google.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## 📌 Overview

This project presents a **non-invasive, video-based machine learning pipeline** for the automated detection of **Blepharospasm** — an involuntary eyelid spasm disorder — using temporal analysis of:

- **Facial Action Units (AU45)** extracted via OpenFace
- **Eye Aspect Ratio (EAR)** computed from 68-point facial landmarks

The pipeline processes frame-level facial data from patient and normal videos, engineers video-level temporal features, and trains multiple classifiers to distinguish blepharospasm from normal blinking patterns.

---

## 🗂️ Repository Contents

```
├── Automated_Detection_of_Blepharospasm_Using_Temporal_Analysis_of_Facial_Action_Units_And_Eye_Aspect_Ratio.ipynb
│   └── Full end-to-end pipeline: data merging → cleaning → feature engineering → ML modeling
├── merging.py          # Script for merging patient and normal datasets
├── test.py             # Utility/test script
└── README.md
```

> **Note:** Dataset CSV files are **not included** in this repository due to size constraints. See the [Dataset](#-dataset) section below.

---

## 🧠 Problem Statement

Blepharospasm is a neurological condition characterized by involuntary, repetitive eyelid contractions. Manual diagnosis is subjective and time-consuming. This project automates detection by analyzing **blink dynamics** over time using computer vision and machine learning.

---

## 🔬 Methodology

### 1. Data Collection & Merging
- **Patient dataset:** 11,507 frames from 21 blepharospasm videos
- **Normal dataset:** 26,737 frames from 23 normal blinking videos
- Combined dataset: **38,244 frames** across **44 videos**
- Labels: `1 = Blepharospasm`, `0 = Normal`

### 2. Data Cleaning
- Filtered frames with **confidence < 0.80** (removed 295 low-quality frames)
- Sorted frames by `video_id` and `timestamp`
- Removed duplicate frames (none found)
- Verified monotonic timestamp ordering per video

### 3. Feature Engineering

#### AU45-Based Temporal Features (per video)
| Feature | Description |
|---|---|
| `blink_count` | Total number of blinks detected |
| `blink_rate` | Blinks per second |
| `mean_duration` | Average blink closure duration (s) |
| `max_duration` | Maximum blink closure duration (s) |
| `p90_duration` | 90th percentile closure duration (s) |
| `percent_closed` | % of frames with eye closed |
| `mean_ibi` | Mean inter-blink interval (s) |
| `std_ibi` | Std deviation of inter-blink interval |
| `min_ibi` | Minimum inter-blink interval (s) |
| `burst_count` | Number of rapid blink bursts (IBI < 1s) |
| `avg_burst_size` | Average burst size |
| `mean_intensity` | Mean AU45 intensity |
| `std_intensity` | Std deviation of AU45 intensity |
| `max_intensity` | Maximum AU45 intensity |

#### EAR-Based Temporal Features (per video)
Eye Aspect Ratio computed using 6 facial landmark points per eye (dlib 68-point model):

```
EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)
```

EAR threshold: **0.20** (below = eye closed)

| Feature | Description |
|---|---|
| `ear_blink_count` | Blinks detected via EAR threshold |
| `ear_blink_rate` | EAR-based blinks per second |
| `ear_mean_duration` | Mean EAR-based closure duration |
| `ear_max_duration` | Max EAR-based closure duration |
| `ear_p90_duration` | 90th percentile EAR closure duration |
| `ear_percent_closed` | % of frames with EAR below threshold |

**Final feature matrix: 44 videos × 20 features**

### 4. Statistical Analysis
- **Welch's t-test** to identify statistically significant features
- **Cohen's d** to measure effect sizes
- Top discriminating features: `blink_count` (p=8.7e-7), `max_intensity` (p=4.1e-5), `p90_duration` (p=2.2e-3)

### 5. Machine Learning Models

All models evaluated using **Stratified 5-Fold Cross-Validation** with `class_weight="balanced"`:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **88.1%** | **92.0%** | **85.0%** | **87.6%** | **96.5%** |
| Random Forest (100 trees) | 88.1% | 90.0% | 85.0% | 86.8% | 94.0% |
| SVM (RBF kernel) | 86.1% | 91.7% | 80.0% | 84.6% | 96.5% |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **OpenFace** | Facial Action Unit (AU45) extraction from video |
| **Python 3** | Core programming language |
| **pandas / numpy** | Data manipulation and numerical computation |
| **scikit-learn** | Machine learning models and evaluation |
| **scipy** | Statistical testing (Welch's t-test) |
| **Google Colab** | Notebook execution environment |

---

## 📦 Dataset

The raw datasets are **not included** in this repository. The pipeline expects:

| File | Description |
|---|---|
| `blepharospasm_dataset.csv` | Frame-level AU features for patient videos (OpenFace output) |
| `final_merged_dataset.csv` | Frame-level AU features for normal videos (OpenFace output) |

Each CSV contains 34 columns including: `video_id`, `frame`, `timestamp`, `confidence`, facial landmark coordinates (`x_*`, `y_*`), and Action Unit columns (`au45_r`, `au45_c`, etc.).

To reproduce results:
1. Record or collect facial videos of blepharospasm patients and normal subjects
2. Process videos through **OpenFace** to extract AU features per frame
3. Upload the resulting CSVs to Google Colab and run the notebook

---

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/srisairevanth/Blepharospasm-detection-openface-ml.git
   cd Blepharospasm-detection-openface-ml
   ```

2. **Open the notebook in Google Colab:**
   - Upload `Automated_Detection_of_Blepharospasm_Using_Temporal_Analysis_of_Facial_Action_Units_And_Eye_Aspect_Ratio.ipynb`
   - Upload your `blepharospasm_dataset.csv` and `final_merged_dataset.csv` to `/content/`

3. **Run all cells sequentially** — the notebook will:
   - Merge and clean the datasets
   - Compute EAR from facial landmarks
   - Engineer temporal features per video
   - Run statistical analysis
   - Train and evaluate ML classifiers

---

## 📊 Key Results

- **Logistic Regression** achieved the best overall performance: **88.1% accuracy** and **96.5% ROC-AUC**
- `blink_count` was the most discriminating feature (Cohen's d = -1.85), with blepharospasm patients showing significantly **fewer but longer blinks**
- `max_intensity` of AU45 was the second most important feature (Cohen's d = -1.41)
- EAR-based features (`ear_percent_closed`, `ear_max_duration`) also showed strong discriminative power

---

## 👤 Author

**Sri Sai Revanth**  
GitHub: [@srisairevanth](https://github.com/srisairevanth)

---

## 📄 License

This project is licensed under the MIT License.
