# Breast Cancer Detection AI (Option A: Mammogram CNN + Option B: Clinical DNN)

An end-to-end Deep Learning Healthcare AI web application built with **TensorFlow / Keras**, **Scikit-learn**, and **Streamlit**, combining **two independent breast cancer classification modules**:

- **Option A — Mammogram Image Detection (Deep Learning + Grad-CAM):** Classifies full-field mammogram scans (`JPG / JPEG / PNG`) into **Benign** or **Malignant** using a fine-tuned **MobileNetV2** CNN trained with strict patient-level splitting on **CBIS-DDSM**, complete with **Grad-CAM** heatmap overlays.
- **Option B — Patient Data Detection (Existing Clinical DNN):** Classifies **30 numerical FNA diagnostic features** (`Mean`, `Standard Error`, `Worst`) from the **Wisconsin Breast Cancer Diagnostic Dataset** into **Benign** or **Malignant** using a `30 → 64 → 32 → 16 → 1` Deep Neural Network.

---

## Academic Project Details

- **Project Title:** BREAST CANCER DETECTION USING DEEP NEURAL NETWORK
- **Student Name:** BHAVANA G CHINMAYI
- **USN:** 4PS24CI005
- **Department:** Computer Science and Engineering (AI&ML)
- **College:** P.E.S. College of Engineering, Mandya
- **Live Deployed App:** https://nppktoqjrrrpkjkfhktg4c.streamlit.app/

---

## Option A: Mammogram Image Detection (CBIS-DDSM + MobileNetV2 + Grad-CAM)

- **Dataset:** **CBIS-DDSM** (Curated Breast Imaging Subset of DDSM) full-field 8-bit PNG mammograms (`3,086` scans across `1,562` unique patients: `1,728` Benign, `1,358` Malignant), matched via DICOM `SeriesInstanceUID` to official CBIS-DDSM case descriptions.
- **Patient-Level Splitting (Zero Data Leakage):** Split via `StratifiedGroupKFold` by `patient_id` into:
  - **Train:** `2,134` scans (`1,081` patients)
  - **Validation:** `443` scans (`219` patients)
  - **Unseen Test:** `509` scans (`262` patients) — `0` patient overlap across any split.
- **Preprocessing & Augmentation:** Breast foreground cropping, 1:1 square padding, `224×224` BICUBIC resizing, `[-1, 1]` normalization, and training-only augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`).
- **Model Architecture:** `MobileNetV2` (ImageNet weights, fine-tuned upper blocks) → `GlobalAveragePooling2D` → `BatchNormalization` → `Dropout(0.35)` → `Dense(128, ReLU)` → `Dropout(0.25)` → `Dense(1, Sigmoid)`.
- **Unseen Patient-Disjoint Test Results (`n = 509`):**
  - **Accuracy:** `63.85%` (`0.6385`)
  - **Precision (Malignant):** `66.67%` (`0.6667`)
  - **Recall (Malignant):** `41.38%` (`0.4138`)
  - **F1-Score:** `51.06%` (`0.5106`)
  - **ROC-AUC:** `0.7072`
  - **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `[[229, 48], [136, 96]]`

---

## Option B: Patient Data Detection (Wisconsin Diagnostic + DNN)

- **Dataset:** Wisconsin Breast Cancer Diagnostic Dataset (`569` samples: `357` Benign, `212` Malignant; `30` features; `0` missing values), mapped as `0 = Benign`, `1 = Malignant`.
- **Architecture:** `Input(30) → Dense(64, ReLU) → Dropout(0.30) → Dense(32, ReLU) → Dropout(0.20) → Dense(16, ReLU) → Dense(1, Sigmoid)` (`4,609` trainable parameters) with `StandardScaler` fit strictly on the stratified 80% training split (`455` train / `114` test).
- **Unseen Test Results (`n = 114`):**
  - **Accuracy:** `98.25%` | **Precision:** `100.00%` | **Recall:** `95.24%` | **F1-Score:** `97.56%` | **ROC-AUC:** `0.9960`
  - **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `[[72, 0], [2, 40]]`

---

## Project Structure

```text
Breast_Cancer_Detection_DNN/
├── app.py                              # Unified Streamlit entry point (Home, Option A, Option B, About)
├── train_model.py                      # Option B DNN training & evaluation pipeline
├── requirements.txt                    # Deployment dependencies
├── run_app.bat                         # Windows launcher
├── .streamlit/config.toml              # Dark theme configuration
├── data/
│   ├── breast_cancer_dataset.csv       # Option B dataset copy
│   └── README.md                       # Dataset setup & documentation
├── model/
│   ├── mammogram_cnn.keras             # Option A trained MobileNetV2 CNN (25.45 MB)
│   ├── mammogram_metrics.json          # Option A real evaluation metrics & curves
│   ├── sample_mammograms/              # 2 unseen CBIS-DDSM test samples for quick verification
│   ├── breast_cancer_dnn.keras         # Option B trained DNN
│   ├── scaler.pkl                      # Option B fitted StandardScaler
│   ├── model_metrics.json              # Option B evaluation metrics & metadata
│   └── sample_patients.json            # Option B unseen test presets
├── modules/
│   ├── image_preprocessing.py          # Option A image validation, crop/pad, resize & scaling
│   ├── image_prediction.py             # Option A cached CNN loader & inference
│   ├── gradcam.py                      # Option A Grad-CAM heatmap overlay
│   ├── option_a_ui.py                  # Option A Streamlit interface
│   └── existing_option_b.py            # Preserved Option B Streamlit interface
├── training/
│   ├── train_mammogram.py              # Option A patient-level split & training pipeline
│   └── evaluate_model.py               # Option A evaluation & metrics export
└── utils/                              # Existing Option B utilities (data_loader, predictor, styles, visualizations)
```

---

## Local Setup & Execution (Windows)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Retrain Option B (Clinical DNN)
python train_model.py

# 3. (Optional) Retrain Option A (requires CBIS-DDSM dataset per data/README.md)
python -m training.train_mammogram

# 4. Run the unified Streamlit web app
streamlit run app.py
```

---

## Medical Safety Disclaimer

> This application is an academic AIML/DL research prototype and is **not** a medical diagnostic system. Its predictions and Grad-CAM heatmaps must **not** be used to diagnose, exclude, or guide treatment of breast cancer. Clinical evaluation by qualified medical professionals is required.
