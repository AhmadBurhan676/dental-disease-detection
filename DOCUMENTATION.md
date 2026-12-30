# DentalVision AI — Technical Documentation

**DentalVision AI** is an automated deep learning multi-label pathology detection system for panoramic dental radiographs (OPGs), trained on the **DENTEX (MICCAI 2023)** benchmark dataset.

> **Medical Disclaimer:** This software is a research prototype and is **not** a certified diagnostic medical device. Outputs, probabilities, and Grad-CAM attention maps are for educational and research purposes only.

---

## 1. Architecture Overview

- **Backbone:** `ResNet50` with adaptive pooling and a 4-class multi-label classification head (`backend/model.py`).
- **Explainability:** Gradient-weighted Class Activation Mapping (**Grad-CAM**) targeting `layer4` to highlight radiographic regions driving predictions.
- **Image Preprocessing:** Contrast Limited Adaptive Histogram Equalization (**CLAHE**) and grayscale inversion.
- **Inference Pipeline:** Unified in `backend/inference.py` and shared by both the FastAPI server and the Streamlit dashboard.

### Target Pathologies (`categories_3`)
1. **Caries** — Enamel and dentin demineralization causing radiolucency.
2. **Deep Caries** — Advanced dentinal caries approaching or contacting the dental pulp.
3. **Periapical Lesion** — Radiolucent areas surrounding root apices.
4. **Impacted** — Teeth prevented from erupting into normal physiological occlusion.

---

## 2. Repository Structure

```text
dental-disease-detection/
├── api/
│   └── index.py                  # Vercel serverless entrypoint
├── backend/
│   ├── app.py                    # FastAPI application & REST endpoints
│   ├── dataset_prep.py           # Patient-leak-free dataset splitting
│   ├── inference.py              # Inference & Grad-CAM generation
│   ├── model.py                  # ResNet50 model & auto-download logic
│   ├── train.py                  # Training loop & checkpointing
│   └── utils.py                  # Image & helper utilities
├── dataset_processed/
│   └── annotations.json          # Processed DENTEX annotations
├── models/
│   ├── metrics.json              # Held-out test evaluation metrics
│   └── training_history.json     # Training loss & validation history
├── public/                       # Static clinical workstation frontend
│   ├── css/style.css
│   ├── js/app.js
│   ├── js/config.js
│   └── index.html
├── scripts/
│   ├── download_dataset.py       # Download & prepare DENTEX dataset
│   ├── download_models_and_datasets.py
│   ├── evaluate.py               # Compute metrics, ROC curves, confusion matrix
│   └── extract_stream.py
├── static/                       # Generated plots, samples, and screenshots
├── tests/                        # Pytest unit & integration tests
├── Dockerfile                    # Container image (port 7860, uvicorn)
├── requirements.txt              # Core runtime dependencies (CPU PyTorch + FastAPI)
├── requirements-dev.txt          # Development & test dependencies
├── requirements-train.txt        # Training dependencies
├── streamlit_app.py              # Streamlit research dashboard
└── vercel.json                   # Vercel static frontend configuration
```

---

## 3. Setup & Running Locally

### Prerequisites
- Python 3.12+
- `pip`

### Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the FastAPI Backend
```bash
python -m backend.app
```
On startup, if `models/dental_model.pth` is not present locally, `backend/model.py` automatically downloads it from GitHub Release `v1.0.0` and verifies its SHA256 checksum.

### Run the Streamlit Dashboard
```bash
streamlit run streamlit_app.py
```

---

## 4. Training & Evaluation

### 1. Download Dataset
```bash
python scripts/download_dataset.py
```
- **Train:** 564 images (80% stratified split)
- **Validation:** 141 images (20% stratified holdout)
- **Test:** 50 images (official DENTEX validation split)

### 2. Train Model
```bash
python -m backend.train --epochs 20 --batch-size 8 --lr 0.0001
```
Saves the best checkpoint to `models/dental_model.pth` and logs convergence to `models/training_history.json`.

### 3. Evaluate Model
```bash
python scripts/evaluate.py
```
Outputs `models/metrics.json` (per-class precision, recall, F1, specificity, ROC-AUC with 95% bootstrap CIs) and saves ROC/confusion matrix plots to `static/`.

---

## 5. Current Evaluation Metrics (`models/metrics.json`)

Evaluated on **50 test images** at threshold `0.5`:

| Metric | Value |
| :--- | :--- |
| **Macro ROC-AUC** | `0.675` |
| **Macro F1** | `0.5364` |
| **Macro Precision** | `0.5312` |
| **Macro Recall** | `0.5964` |
| **Exact Match Accuracy** | `0.16` (8 / 50) |

---

## 6. Testing

Run the test suite with `pytest`:
```bash
pytest tests/ -v
```

---

## 7. Deployment

- **Docker / Hugging Face Spaces:** Configured via `Dockerfile` (exposes port `7860`, runs `uvicorn backend.app:app --host 0.0.0.0 --port 7860` with `DENTAL_AUTO_DOWNLOAD=1`).
- **Vercel:** `vercel.json` serves `public/` as a static frontend decoupled from the backend API.

