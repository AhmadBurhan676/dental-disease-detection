"""
FastAPI Backend Application for Dental OPG Disease Detection (DENTEX Benchmark)
Detects real DENTEX classes:
1. Caries
2. Deep Caries
3. Periapical Lesion
4. Impacted
Provides authentic model inference, Grad-CAM overlays, and evaluation metrics.
No fabricated labels, simulated probabilities, or mock GPU claims.
"""

import os
import sys
import io
import time
import json
import threading
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import cv2
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from backend.model import (
    DentalOPGNet,
    DISEASE_CLASSES,
    DISEASE_METADATA,
    ensure_model_weights,
    load_trained_model,
)
from backend.utils import preprocess_opg, generate_overlay_base64, image_to_base64, build_clinical_report
from backend.inference import run_inference_and_gradcams, composite_heatmap

app = FastAPI(
    title="DentalVision AI - Panoramic Radiography Analysis",
    description="Multi-label Dental Radiography Classifier trained on the DENTEX Benchmark (Hamamci et al., MICCAI 2023).",
    version="2.3.0"
)

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "https://dental-disease-detection-mu.vercel.app,http://127.0.0.1:8000,http://localhost:8000",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

PUBLIC_DIR = BASE_DIR / "public"
STATIC_DIR = BASE_DIR / "static"
PUBLIC_STATIC_DIR = PUBLIC_DIR / "static"
MODELS_DIR = BASE_DIR / "models"

for _d in (STATIC_DIR / "samples", PUBLIC_STATIC_DIR / "samples", MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

if (PUBLIC_DIR / "css").exists():
    app.mount("/css", StaticFiles(directory=str(PUBLIC_DIR / "css")), name="css")
if (PUBLIC_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=str(PUBLIC_DIR / "js")), name="js")
if PUBLIC_STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(PUBLIC_STATIC_DIR)), name="static")
elif STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

device = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
model_instance = None
model_lock = threading.Lock()


def get_or_load_model():
    """Lazily load model weights. Downloads verified release weights on Vercel if needed."""
    global model_instance
    with model_lock:
        if model_instance is None and TORCH_AVAILABLE:
            weights_file = MODELS_DIR / "dental_model.pth"
            resolved_path = None
            if weights_file.exists():
                resolved_path = weights_file
            elif os.environ.get("VERCEL") or os.environ.get("DENTAL_AUTO_DOWNLOAD") == "1":
                resolved_path = ensure_model_weights(local_path=str(weights_file))
            if resolved_path is not None:
                model_instance = load_trained_model(
                    weights_path=str(resolved_path),
                    device=device
                )
        return model_instance


def get_system_info():
    """Return honest hardware and environment information."""
    cuda_avail = TORCH_AVAILABLE and torch.cuda.is_available()
    runtime_env = "Vercel Serverless" if os.environ.get("VERCEL") else "Local Server"
    if cuda_avail:
        gpu_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return {
            "device": "cuda",
            "name": gpu_name,
            "vram_gb": round(total_vram, 2),
            "pytorch_version": torch.__version__,
            "runtime": runtime_env,
        }
    return {
        "device": "cpu",
        "name": f"CPU ({runtime_env})",
        "pytorch_version": torch.__version__ if TORCH_AVAILABLE else "Not installed",
        "runtime": runtime_env,
    }


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = PUBLIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h1>DentalVision AI Backend Ready</h1><p>API docs available at <a href='/docs'>/docs</a>.</p>")


@app.get("/api/health")
async def health_check():
    """Lightweight health & warm-up endpoint for Hugging Face Space."""
    model_ready = get_or_load_model() is not None
    return {
        "status": "ok",
        "model_ready": model_ready,
        "runtime": get_system_info()["runtime"],
    }


@app.get("/api/model-info")
async def get_model_info():
    """Return model configuration and evaluation metrics."""
    metrics_file = MODELS_DIR / "metrics.json"
    metrics = {}
    if metrics_file.exists():
        try:
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
        except Exception:
            pass

    model_ready = get_or_load_model() is not None

    return {
        "status": "ready" if model_ready else "unavailable",
        "model_architecture": "DentalOPGNet (ResNet50 Backbone + Multi-Label Head)",
        "input_resolution": "512 x 256 inference (2:1 panoramic aspect ratio)",
        "dataset": {
            "name": "DENTEX (MICCAI 2023 Challenge)",
            "source": "ibrahimhamamci/DENTEX (Hugging Face)",
            "license": "CC BY-NC-SA 4.0",
            "splits": {"train": 564, "val": 141, "test": 50},
            "excluded_note": "Periodontitis is not annotated in DENTEX and is excluded.",
        },
        "disease_classes": [
            {
                "name": meta["name"],
                "category": meta["category"],
                "description": meta["description"],
                "hallmarks": meta["hallmarks"],
                "educational_note": meta["clinical_guidance"],
            }
            for meta in DISEASE_METADATA.values()
        ],
        "hardware": get_system_info(),
        "metrics": metrics,
        "disclaimer": "Research prototype. Not a diagnostic device. Findings must be reviewed by a qualified dentist."
    }


@app.get("/api/samples")
async def list_sample_opgs():
    """List sample panoramic radiographs with authentic DENTEX test ground truth."""
    for base in (PUBLIC_STATIC_DIR / "samples", STATIC_DIR / "samples"):
        manifest_path = base / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                return manifest
            except Exception:
                pass

    sample_files = sorted(
        list((PUBLIC_STATIC_DIR / "samples").glob("*.png"))
        or list((STATIC_DIR / "samples").glob("*.png"))
    )
    return [
        {
            "id": idx + 1,
            "title": s_path.stem.replace("_", " ").title(),
            "filename": s_path.name,
            "url": f"/static/samples/{s_path.name}",
            "ground_truth": [],
        }
        for idx, s_path in enumerate(sample_files)
    ]


def _run_prediction_pipeline(model, pil_img: Image.Image, filename: str, enhance: bool) -> dict:
    """Shared real inference + Grad-CAM overlay builder."""
    t0 = time.time()
    try:
        res, cams = run_inference_and_gradcams(model, pil_img, device=device)
        probs = res["probabilities"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    elapsed_ms = (time.time() - t0) * 1000.0

    raw_np = np.array(pil_img.resize((1024, 512), Image.Resampling.BILINEAR))
    display_np = raw_np
    if enhance:
        from backend.utils import enhance_radiograph_clahe
        display_np = enhance_radiograph_clahe(raw_np)

    composite_cam = composite_heatmap(cams, probs)
    overlay_composite_b64 = generate_overlay_base64(display_np, composite_cam)

    per_class_cams = {
        cls_name: generate_overlay_base64(display_np, cam_arr)
        for cls_name, cam_arr in cams.items()
    }

    sys_info = get_system_info()
    report = build_clinical_report(probs, elapsed_ms=elapsed_ms, device_name=sys_info["name"])

    return {
        "success": True,
        "filename": filename,
        "report": report,
        "visualizations": {
            "raw_image": image_to_base64(raw_np),
            "original_image": image_to_base64(display_np),
            "composite_heatmap": overlay_composite_b64,
            "per_class_heatmaps": per_class_cams,
        }
    }


class SamplePredictRequest(BaseModel):
    filename: str
    enhance: bool = True


@app.post("/api/predict")
async def predict_dental_opg(file: UploadFile = File(...), enhance: bool = True):
    """
    Inference endpoint: accepts uploaded panoramic radiograph, runs ResNet50 + Grad-CAM.
    Returns HTTP 503 if model weights are unavailable.
    """
    model = get_or_load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model weights not found or temporarily unavailable."
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")

    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {e}")

    return _run_prediction_pipeline(model, pil_img, file.filename or "uploaded_opg", enhance)


@app.post("/api/predict-sample")
async def predict_sample_opg(req: SamplePredictRequest):
    """Run inference on a bundled DENTEX test sample without re-uploading large PNG payloads."""
    model = get_or_load_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model weights not found or temporarily unavailable."
        )

    safe_name = Path(req.filename).name
    sample_path = None
    for base in (PUBLIC_STATIC_DIR / "samples", STATIC_DIR / "samples"):
        cand = base / safe_name
        if cand.exists() and cand.is_file():
            sample_path = cand
            break

    if sample_path is None:
        raise HTTPException(status_code=404, detail=f"Sample radiograph '{safe_name}' not found.")

    pil_img = Image.open(sample_path).convert("RGB")
    return _run_prediction_pipeline(model, pil_img, safe_name, req.enhance)


@app.get("/api/training-status")
async def get_training_status():
    """Return genuine training history from models/training_history.json."""
    history_file = MODELS_DIR / "training_history.json"
    if history_file.exists():
        try:
            with open(history_file, "r") as f:
                history = json.load(f)
            return {
                "trained": True,
                "history": history,
                "hardware": get_system_info()
            }
        except Exception:
            pass

    return {
        "trained": False,
        "message": "No training history available.",
        "hardware": get_system_info()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)
