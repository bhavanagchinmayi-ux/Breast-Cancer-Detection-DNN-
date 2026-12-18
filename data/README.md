# Datasets Documentation

This project combines two distinct datasets across its two detection modules:

---

## Option A: Mammogram Image Detection Dataset (CBIS-DDSM)

- **Dataset:** Curated Breast Imaging Subset of DDSM (**CBIS-DDSM**), sourced from the open-access `dbaek111/CBIS-DDSM_1024` 8-bit PNG release paired with official CBIS-DDSM case metadata (`ACSG-64/CBIS-DDSM-description-corrected`: `calc_case_description_*.csv` and `mass_case_description_*.csv`).
- **Total Full-Field Mammogram Images:** `3,086` PNG scans (`1024 × 1024` grayscale)
- **Unique Patients:** `1,562` unique `patient_id` identifiers (100% of images matched via DICOM `SeriesInstanceUID`)
- **Ground-Truth Label Mapping:**
  - `0` → **Benign** (`1,728` scans: `BENIGN` and `BENIGN_WITHOUT_CALLBACK`)
  - `1` → **Malignant** (`1,358` scans: `MALIGNANT`)
- **Patient-Level Split Strategy (Zero Data Leakage):**
  All images are split strictly by `patient_id` using `StratifiedGroupKFold` / patient-grouped stratification into **Train**, **Validation**, and **Test** sets so that no patient's scans ever appear in more than one split.
- **Storage Note:** Raw mammogram images (`637 MB` archive / `3,086` PNGs) are stored locally outside the Git repository (`D:\datasets\cbis_ddsm\`) and are excluded via `.gitignore` so huge datasets are not uploaded to GitHub or bundled into Streamlit Cloud.

### Re-downloading CBIS-DDSM Locally (No Kaggle Auth Required)
If you wish to re-run `training/train_mammogram.py` on another machine:
1. Download `CBIS-DDSM_full_1024.zip` from `https://huggingface.co/datasets/dbaek111/CBIS-DDSM_1024/resolve/main/CBIS-DDSM_full_1024.zip` and extract it to `D:\datasets\cbis_ddsm\extracted` (or pass `--data-dir`).
2. Download the 4 case description CSVs from `https://huggingface.co/datasets/ACSG-64/CBIS-DDSM-description-corrected` into `D:\datasets\cbis_ddsm\meta` (or pass `--meta-dir`).
3. Run:
   ```powershell
   D:\bc_dnn_venv\Scripts\python.exe -m training.train_mammogram
   ```

---

## Option B: Patient Tabular Measurements Dataset (Wisconsin Diagnostic)

- **File:** `data/breast_cancer_dataset.csv` (exported from `sklearn.datasets.load_breast_cancer`)
- **Total Records:** `569` (`357` Benign, `212` Malignant)
- **Features:** `30` numerical FNA cell-nucleus measurements (`Mean`, `Standard Error`, `Worst`)
- **Target Mapping:** `0` → **Benign**, `1` → **Malignant**
