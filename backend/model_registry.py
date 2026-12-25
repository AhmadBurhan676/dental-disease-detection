"""
Model & Dataset Registry for DentalVision AI
Discovers and integrates all locally downloaded models (backbones + YOLO/ONNX detectors)
and datasets (DENTEX, dental_panoramic_yolo, Orvile samples) into the backend.
"""

from pathlib import Path
from typing import Dict, List, Any

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATASET_RAW_DIR = BASE_DIR / "dataset_raw"


def list_available_models() -> List[Dict[str, Any]]:
    """Catalog all downloaded models in models/."""
    catalog: List[Dict[str, Any]] = []

    # 1. Torchvision Backbones
    backbones_dir = MODELS_DIR / "backbones"
    if backbones_dir.exists():
        for p in sorted(backbones_dir.glob("*.pth")):
            catalog.append({
                "id": p.stem,
                "name": p.stem.replace("_imagenet", "").upper(),
                "type": "PyTorch Backbone",
                "format": "pth",
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "path": str(p.relative_to(BASE_DIR)).replace("\\", "/"),
                "ready": True,
            })

    # 2. Liodon Dental Panoramic Detector (YOLO / ONNX)
    liodon_dir = MODELS_DIR / "liodon_dental_detector"
    if liodon_dir.exists():
        for ext in ("*.pt", "*.onnx"):
            for p in sorted(liodon_dir.glob(ext)):
                catalog.append({
                    "id": f"liodon_{p.stem}",
                    "name": f"Liodon Dental Detector ({p.name})",
                    "type": "Object Detector (Caries, Periapical, Impacted)",
                    "format": p.suffix.lstrip("."),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "path": str(p.relative_to(BASE_DIR)).replace("\\", "/"),
                    "ready": True,
                })

    # 3. Fine-tuned DentalOPGNet checkpoint
    trained_pth = MODELS_DIR / "dental_disease_model.pth"
    if trained_pth.exists():
        catalog.append({
            "id": "dental_opg_net",
            "name": "DentalOPGNet (Fine-tuned)",
            "type": "Multi-Label Classifier",
            "format": "pth",
            "size_mb": round(trained_pth.stat().st_size / (1024 * 1024), 2),
            "path": str(trained_pth.relative_to(BASE_DIR)).replace("\\", "/"),
            "ready": True,
        })

    return catalog


def list_available_datasets() -> List[Dict[str, Any]]:
    """Catalog all downloaded datasets in dataset_raw/."""
    datasets: List[Dict[str, Any]] = []

    # 1. DENTEX Dataset
    dentex_dir = DATASET_RAW_DIR / "dentex"
    if dentex_dir.exists():
        zips = list(dentex_dir.rglob("*.zip"))
        total_mb = round(sum(z.stat().st_size for z in zips) / (1024 * 1024), 2)
        datasets.append({
            "id": "dentex",
            "name": "DENTEX (MICCAI Panoramic X-Ray Challenge)",
            "source": "ibrahimhamamci/DENTEX",
            "archives": [z.name for z in zips],
            "total_size_mb": total_mb,
            "path": "dataset_raw/dentex",
            "ready": any(z.name == "training_data.zip" for z in zips),
        })

    # 2. Dental Panoramic YOLO Dataset
    yolo_dir = DATASET_RAW_DIR / "dental_panoramic_yolo"
    if yolo_dir.exists():
        img_count = sum(1 for _ in yolo_dir.rglob("*.jpg")) + sum(1 for _ in yolo_dir.rglob("*.png"))
        lbl_count = sum(1 for _ in yolo_dir.rglob("*.txt"))
        datasets.append({
            "id": "dental_panoramic_yolo",
            "name": "Dental Panoramic X-Ray YOLO",
            "source": "hetusuki/dental-panoramic-xray-yolo",
            "image_count": img_count,
            "label_count": lbl_count,
            "path": "dataset_raw/dental_panoramic_yolo",
            "ready": img_count > 0,
        })

    # 3. Orvile / Román et al. Samples
    samples = list(DATASET_RAW_DIR.glob("sample_*"))
    if samples:
        datasets.append({
            "id": "orvile_samples",
            "name": "Orvile / Román et al. (Sensors 2021) Samples",
            "source": "Zenodo 4457648",
            "image_count": len(samples),
            "path": "dataset_raw",
            "ready": True,
        })

    return datasets
