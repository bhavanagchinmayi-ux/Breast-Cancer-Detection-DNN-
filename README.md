# Breast Cancer Detection Using Deep Neural Network (DNN)

An end-to-end Deep Learning web application built with **TensorFlow / Keras**, **Scikit-learn**, and **Streamlit** to classify breast tumor diagnostic measurements into **BENIGN** (non-cancerous) or **MALIGNANT** (cancerous).

## Academic Project Details

- **Project Title:** BREAST CANCER DETECTION USING DEEP NEURAL NETWORK
- **Student Name:** BHAVANA G CHINMAYI
- **USN:** 4PS24CI005
- **Department:** Computer Science and Engineering (AI&ML)
- **College:** P.E.S. College of Engineering, Mandya

---

## Dataset & Target Mapping

- **Dataset:** Wisconsin Breast Cancer Diagnostic Dataset (`sklearn.datasets.load_breast_cancer`)
- **Samples:** 569 total (357 Benign, 212 Malignant)
- **Features:** 30 numerical diagnostic features computed from digitized fine needle aspirate (FNA) images, grouped into:
  - **A. Mean Measurements** (10 features)
  - **B. Standard Error Measurements** (10 features)
  - **C. Worst Measurements** (10 features)
- **Missing Values:** Verified (`0` missing values; median imputation safeguard included in `utils/data_loader.py`)
- **Target Mapping:** Explicitly remapped for medical binary classification clarity:
  - `0` → **Benign** (Non-cancerous)
  - `1` → **Malignant** (Cancerous, positive class)

---

## Deep Neural Network (DNN) Architecture & Design Choices

```text
Input (30 standardized features)
  └── Dense(64, activation="relu")
        └── Dropout(0.30)
              └── Dense(32, activation="relu")
                    └── Dropout(0.20)
                          └── Dense(16, activation="relu")
                                └── Dense(1, activation="sigmoid") -> P(Malignant)
```

- **Input Standardization (`StandardScaler`):** Fit strictly on the stratified 80% training split (`455` samples) and applied to the 20% unseen test split (`114` samples) and live user inputs to prevent data leakage.
- **Hidden Layers & ReLU:** Progressive funnel (`64 → 32 → 16` neurons, `4,609` total trainable parameters) balances representational capacity against the dataset size (`569` samples).
- **Regularization (`Dropout` + `EarlyStopping`):** Dropout (`0.30` and `0.20`) and `EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)` mitigate overfitting.
- **Optimizer & Loss:** `Adam(learning_rate=0.001)` with `binary_crossentropy` loss.

---

## Evaluated Model Performance (Unseen 20% Test Split, n = 114)

| Metric | Value |
| :--- | :--- |
| **Accuracy** | **98.25%** |
| **Precision (Malignant)** | **100.00%** |
| **Recall (Malignant)** | **95.24%** |
| **F1-Score (Malignant)** | **97.56%** |
| **ROC-AUC** | **0.9960** |
| **Confusion Matrix `[[TN, FP], [FN, TP]]`** | `[[72, 0], [2, 40]]` |
| **Epochs Trained** | 30 (Best weights restored from Epoch 15) |

---

## Project Structure

```text
Breast_Cancer_Detection_DNN/
├── app.py                        # Streamlit web application (Dashboard, Prediction, Performance, Architecture)
├── train_model.py                # Standalone ML/DNN training, evaluation & artifact export pipeline
├── requirements.txt              # Python dependencies
├── run_app.bat                   # Windows one-click Streamlit launcher
├── README.md                     # Project documentation
├── .streamlit/
│   └── config.toml               # Dark theme configuration
├── data/
│   └── breast_cancer_dataset.csv # Exported Wisconsin dataset with decoded diagnosis labels
├── model/
│   ├── breast_cancer_dnn.keras   # Saved TensorFlow/Keras DNN model
│   ├── scaler.pkl                # Fitted StandardScaler (fit on training split only)
│   ├── model_metrics.json        # Real training history, ROC, confusion matrix, and feature metadata
│   └── sample_patients.json      # Actual unseen test-set Benign & Malignant sample profiles
└── utils/
    ├── __init__.py
    ├── data_loader.py            # Dataset loading, target mapping verification & feature metadata
    ├── predictor.py              # Cached model/scaler loading, input validation & live DNN inference
    ├── styles.py                 # Dark navy/cyan/purple glassmorphism CSS & SVG gauge components
    └── visualizations.py         # Matplotlib/Seaborn charts & DNN architecture SVG diagram
```

---

## Setup & Execution Instructions (Windows)

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```
*(If using the local virtual environment created on `D:\bc_dnn_venv`, prefix commands with `D:\bc_dnn_venv\Scripts\python.exe`.)*

### 2. Train & Save the DNN Model
```powershell
python train_model.py
```
This exports `data/breast_cancer_dataset.csv` and generates `model/breast_cancer_dnn.keras`, `model/scaler.pkl`, `model/model_metrics.json`, and `model/sample_patients.json`.

### 3. Launch the Web Application
```powershell
streamlit run app.py
```
Or double-click `run_app.bat` on Windows.

---

## Academic Disclaimer

> This application is an academic demonstration and is not a medical diagnostic tool. Predictions must not replace professional medical evaluation. Model output scores are neural network sigmoid activations and are not clinically validated probabilities.
