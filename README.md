# Pulmonary Nodule Diagnostic Intelligence (CADx) & Decision Support System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.15+-blueviolet.svg)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-Supported-2496ed.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A research prototype for measuring and assessing a single lung nodule on one CT slice. It combines a small CNN with the **Fleischner Society 2017** follow-up rules and the **Brock (PanCan)** risk model, and exports DICOM Structured Reports and PDF reports.

> [!WARNING]
> **The included model was trained on synthetic drawings, not patient scans.** Its benign/malignant output, confidence and saliency maps have no clinical meaning, and its score is known to rise with image noise. The app, reports and API state this in their output. Only the nodule outline has been tested on real CT data; nothing is clinically validated. See [Training on Real Data](#-training-on-real-data).

---

## 📋 Table of Contents
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Clinical & Scientific Foundation](#-clinical--scientific-foundation)
- [Project Directory Structure](#-project-directory-structure)
- [Installation & Setup](#-installation--setup)
- [Usage & Running](#-usage--running)
  - [1. PACS Desktop Application](#1-pacs-desktop-application)
  - [2. FastAPI REST Microservice](#2-fastapi-rest-microservice)
  - [3. Docker Container](#3-docker-container)
  - [4. End-to-End Pipeline Verification](#4-end-to-end-pipeline-verification)
- [Training on Real Data](#-training-on-real-data)
- [Testing & Quality Assurance](#-testing--quality-assurance)
- [Regulatory & Clinical Disclaimer](#-regulatory--clinical-disclaimer)

## Key Features

- **DICOM ingestion:** Reads 16-bit DICOM with pydicom, converts to
  Hounsfield Units using rescale slope and intercept, and applies a lung
  window (center -600 HU, width 1500 HU).
- **PNG/JPG input:** Brightness is converted back to approximate HU, assuming
  the image was saved with the standard lung window above. Prefer DICOM.
- **Quality gate:** The desktop app and `/predict` reject non-CT DICOM files,
  slices without soft tissue, and slices with too little lung.
- **Single-slice input:** The included model reads one whole axial slice.
  Code for three-slice (2.5D) input exists, but no trained model uses it.
- **Compact CNN:** `NoduleCNN` has 388,577 parameters (1-channel) and
  389,153 (3-channel). Global Average Pooling replaces a 33.5M-parameter
  dense layer and makes it resolution-agnostic.
- **ONNX export:** FP32 and INT8 models. Measured on CPU over 50
  iterations: FP32 25.22 ms per slice, INT8 31.36 ms per slice. INT8 is
  not smaller or faster, because only MatMul/Gemm layers are quantized
  and most weights are in Conv2d layers.
- **Temperature scaling:** Implemented as a PyTorch module. The stored
  temperature in `model/calibrator.pth` is 0.913. It was fitted on synthetic
  data, so the confidence is not clinically calibrated.
- **Explainability:** Grad-CAM, Grad-CAM++, Score-CAM and Integrated
  Gradients, with context-managed hooks. Hook cleanup is covered by tests.
- **Morphometry:** RECIST 1.1 longest and perpendicular diameters and
  Consolidation-to-Tumor Ratio, measured on a single axial slice. The
  nodule is outlined by a small U-Net trained on LIDC-IDRI radiologist
  outlines; without its weights, a fixed HU threshold is used. Click on the
  nodule and check the outline: see [Outline Accuracy](#outline-accuracy).
  Spiculation is a 2D contour heuristic.
- **Clinical rules:** Fleischner 2017 lookup by size, nodule type, number of
  nodules and patient risk group (if the risk group is not stated, both
  options are shown), and the Brock
  (PanCan) logistic model (age, sex, family history, emphysema, size,
  lobe, spiculation).
- **Reporting:** DICOM Basic Text Structured Reports and multi-page PDF
  reports (ReportLab), each stating what the model was trained on and
  stamped with the model SHA-256 and Git commit SHA.
- **Interfaces:** Tkinter desktop viewer and a FastAPI service
  (`/health`, `/predict`, `/explain`) with Docker and Docker Compose.
  
## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Raw Thoracic CT Scan (DICOM)"] --> B["HU Conversion & Pulmonary Windowing\n(L: -600 HU, W: 1500 HU)"]
    B --> C{"Input Quality Gate & OOD Detector"}
    C -- "Invalid / Out of Bounds" --> C_Reject["Reject Slice / Flag Warning"]
    C -- "Valid Parenchyma" --> D["Single Axial Slice\n(256 x 256)"]
    
    D --> E["NoduleCNN Classifier\n(GAP Head, ~388K params)"]
    E --> F["Logits"]
    F --> G["Temperature Scaling"]
    G --> H["Model Score\n(synthetic training: no clinical meaning)"]

    D --> I["Explainability Engine\n(Grad-CAM / Grad-CAM++ / Score-CAM)"]
    I --> J["Saliency Heatmap Overlay"]

    B --> K["Anatomical Nodule Segmenter"]
    K --> L["RECIST 1.1 Sizing (d_long x d_perp)\n& Consolidation Ratio (CTR)"]

    H & L & M["Patient Risk Profile"] --> N["Clinical Rules Engine"]
    N --> O["Fleischner Society 2017 Guidance"]
    N --> P["Brock (PanCan) Risk Calculation"]

    H & J & L & O & P --> Q["Provenance Stamping\n(training data + SHA-256 + Git SHA)"]
    Q --> R1["PACS Desktop Interface (Tkinter)"]
    Q --> R2["FastAPI REST Microservice"]
    Q --> R3["DICOM Basic Text SR"]
    Q --> R4["PDF Research Report"]
```

---

## 🔬 Clinical & Scientific Foundation

1. **Fleischner Society 2017 Guidelines (follow-up rules):** *MacMahon H, et al. Guidelines for Management of Incidental Pulmonary Nodules Detected on CT Images: From the Fleischner Society 2017. Radiology 2017; 284(1):228-243.*
2. **Fleischner Society nodule measurement:** *Bankier AA, et al. Recommendations for Measuring Pulmonary Nodules at CT: A Statement from the Fleischner Society. Radiology 2017; 285(2):584-600.*
3. **Brock University / PanCan Risk Model:** *McWilliams A, et al. Probability of Cancer in Pulmonary Nodules Detected on First Screening CT. N Engl J Med 2013; 369:910-919.*
4. **RECIST 1.1 Criteria:** *Eisenhauer EA, et al. New response evaluation criteria in solid tumours: Revised RECIST guideline (version 1.1). Eur J Cancer 2009; 45(2):228-247.*
5. **LIDC-IDRI Cohort** (used by the LIDC training scripts, not by the included model): *Armato SG 3rd, et al. The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI). Med Phys 2011; 38(2):915-931.* Data: *Armato SG 3rd, et al. Data From LIDC-IDRI. The Cancer Imaging Archive, 2015. doi:10.7937/K9/TCIA.2015.LO9QL9SX* (CC BY 3.0).

---

## 📂 Project Directory Structure

```text
├── assets/                     # Application icons and GUI resources
├── data/                       # LIDC dataset ingestion and crop loaders
├── dist/                       # Output artifacts, ONNX models, and reports
│   └── onnx/                   # Exported FP32 and INT8 ONNX models
├── expert_system/              # Clinical guideline rules & risk calculators
│   ├── brock_model.py          # Brock University (PanCan) logistic model
│   └── rules.py                # Fleischner Society 2017 decision tree
├── explainability/             # Explainable AI & Uncertainty Calibration
│   ├── calibration_and_saliency.py # Temperature scaling, ECE, Score-CAM
│   └── gradcam.py              # Context-managed Grad-CAM & Grad-CAM++
├── model/                      # PyTorch neural network definitions & weights
│   ├── model.py                # NoduleCNN architecture & inference pipeline
│   ├── best_model.pth          # Prototype weights (synthetic training data)
│   ├── calibrator.pth          # Temperature fitted on synthetic data
│   └── nodule_outline.pth      # Outline network trained on LIDC-IDRI
├── preprocessing/              # Medical image transformation & segmentation
│   ├── nodule_segmenter.py     # RECIST 1.1 morphometry & CTR calculation
│   ├── nodule_unet.py          # Nodule outline network
│   └── volume_ood.py           # 2.5D context stacker & HU OOD quality gate
├── reports/                    # Clinical documentation and PACS outputs
│   ├── dicom_sr.py             # DICOM Part 10 Structured Reporting (SR)
│   ├── lineage.py              # Provenance & audit hashing
│   └── pdf_adapter.py          # Multipage ReportLab clinical PDF generator
├── scripts/                    # Verification, ONNX export, and training
│   ├── export_onnx.py          # PyTorch to ONNX quantization exporter
│   ├── train_baseline.py       # Synthetic-data training (source of the included weights)
│   ├── build_lidc_crops.py     # LIDC-IDRI nodule patches
│   ├── fetch_lidc_slices.py    # Full slices for the outline network
│   ├── train_segmenter.py      # Outline network: training and evaluation
│   ├── train_lidc.py           # Patient-disjoint LIDC training
│   └── verify_e2e.py           # End-to-end integration smoke test
├── service/                    # REST microservice
│   └── app.py                  # FastAPI server with /health, /predict, /explain
├── tests/                      # Automated unit and integration test suite
├── utils/                      # DICOM I/O, windowing, and metric utilities
├── Dockerfile                  # Container definition
├── docker-compose.yml          # Container orchestration configuration
├── gui.py                      # Multi-threaded desktop PACS viewer
├── requirements.txt            # Python dependencies
└── start.bat                   # Interactive Windows launcher
```

---

## ⚙️ Installation & Setup

### Prerequisites
* Python 3.10 or higher
* Recommended: Virtual Environment (`venv` or `conda`)

```bash
# Clone the repository
git clone https://github.com/Ahmed151-badawy/Lung_Nodule_scanner.git
cd Lung_Nodule_scanner

# Create and activate a virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🖥️ Usage & Running

### 1. PACS Desktop Application
Launch the PACS desktop interface for interactive nodule inspection, zoom/pan navigation, seed-point segmentation, and one-click PDF/DICOM SR generation:

```bash
python gui.py
```
*(Or double-click `start.bat` on Windows and select Option `1`)*

### 2. FastAPI REST Microservice
Run the REST service:

```bash
uvicorn service.app:app --host 0.0.0.0 --port 8000 --reload
```
Interactive OpenAPI documentation will be accessible at:
* Swagger UI: `http://localhost:8000/docs`
* ReDoc: `http://localhost:8000/redoc`

#### Example Endpoint Usage:
* `GET /health` - Checks model readiness, device, and service status.
* `POST /predict` - Uploads a CT slice (DICOM or image) with an optional nodule position (`seed_x`, `seed_y`) and patient details; returns the model score, measurements, Brock estimate and Fleischner lookup.
* `POST /explain` - Uploads an 8-bit image (not DICOM), returns a base64-encoded Grad-CAM saliency overlay.

### 3. Docker Container
Build and start the containerized service:

```bash
# Build and run with Docker Compose
docker-compose up --build -d

# Check health probe
curl -f http://localhost:8000/health
```

### 4. End-to-End Pipeline Verification
Run the end-to-end smoke test (draws a synthetic CT slice, tests quality gate, generates Grad-CAM, computes RECIST 1.1 & Brock risk, and produces PDF/DICOM SR reports in `dist/`):

```bash
python scripts/verify_e2e.py
```

---

## 🧠 Training on Real Data

The LIDC-IDRI pipeline downloads only the CT slices it needs (about 1 GB of the 133 GB dataset) and runs on a CPU:

```bash
pip install pylidc idc-index
python scripts/build_lidc_crops.py --source archive --limit 10 --preview 12   # check data/lidc_crops/preview.png first
python scripts/build_lidc_crops.py --source archive
python scripts/train_lidc.py --out model/lidc_candidate
```

**First result (December 2026): not good enough to use.** 879 nodules from 535 patients, tested on 130 nodules from 81 patients not used in training:

| Test-set AUROC | Value (95% CI) |
|---|---|
| CNN | 0.821 (0.726-0.908) |
| Nodule diameter alone | 0.924 (0.862-0.978) |

Two other random splits gave the same ranking, so the included model has not been replaced.

### Outline Accuracy

`scripts/fetch_lidc_slices.py` and `scripts/train_segmenter.py` train the outline network. Final check on 184 nodules from 107 patients not used for training or tuning, against the outline shared by at least half of the radiologists:

| | Network | HU threshold (previous method) |
|---|---|---|
| Median overlap (Dice) | 0.91 | 0.84 |
| Outline missing or badly wrong (Dice < 0.5) | 3% | 19% |
| Size within 25% of the radiologists' | 86% | 60% |
| Draws an outline where nothing was annotated | 9% | 39% |

Limits: one slice per nodule, clicks near the nodule centre, LIDC scans only, nodules of about 3-40 mm.

To install a trained classifier, copy its `best_model.pth`, `best_model.meta.json` and `calibrator.pth` into `model/`; the app and reports then describe the new training data automatically. LIDC labels are radiologists' ratings of suspicion, not biopsy results, so clinical claims would still need pathology-confirmed data and independent validation.

---

## 🧪 Testing & Quality Assurance

The automated tests use synthetic images only. They check that the software behaves as intended, not that its results are clinically accurate. They cover:
* Model parameter limits (<1M params) and spatial-resolution invariance.
* Cleanup of Grad-CAM hooks.
* Temperature scaling numerical correctness and ECE calculations.
* DICOM slope/intercept conversion and HU window boundary clipping.
* Out-of-distribution quality gating (empty air scans & non-CT modality rejection), including DICOM and PNG uploads.
* RECIST 1.1 dual-axis accuracy and Consolidation-to-Tumor Ratio (CTR).
* Fleischner inputs: nodule type, number of nodules and risk group.
* Brock University (PanCan) risk calculator boundaries.
* DICOM Part 10 SR tag generation, ReportLab PDF creation and the training-data notice.

Run all tests via `unittest`:

```bash
python -m unittest discover tests
```

---


  
## ⚖️ Regulatory & Clinical Disclaimer

> [!CAUTION]
> **RESEARCH & INVESTIGATIONAL PROTOTYPE ONLY**  
> This software system is developed strictly for research, benchmarking, and educational purposes. It is **NOT** a certified Medical Device (SaMD) and has not received clearance or approval from the U.S. Food and Drug Administration (FDA), CE marking under the European Medical Device Regulation (EU MDR), or equivalent health authorities. It must **NOT** be used as a primary diagnostic tool or to guide direct patient management without qualified radiologist over-read. All clinical decisions remain the sole legal responsibility of the licensed treating medical team.

