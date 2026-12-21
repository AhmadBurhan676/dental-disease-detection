"""
Download multiple dental OPG pretrained models and datasets into models/ and dataset_raw/.
"""
import os
from pathlib import Path
from huggingface_hub import snapshot_download, HfApi
import torch
import torchvision.models as tv_models

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "dataset_raw"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATASET_DIR.mkdir(parents=True, exist_ok=True)

print("=== 1. Downloading Torchvision Pretrained Backbones ===")
backbones_dir = MODELS_DIR / "backbones"
backbones_dir.mkdir(exist_ok=True)

backbone_specs = {
    "resnet50": (tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT),
    "densenet121": (tv_models.densenet121, tv_models.DenseNet121_Weights.DEFAULT),
    "efficientnet_b0": (tv_models.efficientnet_b0, tv_models.EfficientNet_B0_Weights.DEFAULT),
    "convnext_tiny": (tv_models.convnext_tiny, tv_models.ConvNeXt_Tiny_Weights.DEFAULT),
}

for name, (fn, weights) in backbone_specs.items():
    out_path = backbones_dir / f"{name}_imagenet.pth"
    if out_path.exists():
        print(f"  [SKIP] {name} already exists at {out_path}")
        continue
    try:
        print(f"  [DOWN] Downloading {name}...")
        m = fn(weights=weights)
        torch.save(m.state_dict(), out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  [OK]   Saved {name} ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"  [ERR]  {name}: {e}")

print("\n=== 2. Downloading Hugging Face Dental Models ===")
hf_models = [
    ("liodon-ai/dental-panoramic-detector", MODELS_DIR / "liodon_dental_detector"),
]
for repo_id, local_dir in hf_models:
    try:
        print(f"  [DOWN] {repo_id} -> {local_dir}")
        snapshot_download(repo_id=repo_id, repo_type="model", local_dir=str(local_dir))
        print(f"  [OK]   Downloaded {repo_id}")
    except Exception as e:
        print(f"  [ERR]  {repo_id}: {e}")

print("\n=== 3. Downloading Hugging Face Dental OPG Datasets ===")
hf_datasets = [
    ("hetusuki/dental-panoramic-xray-yolo", DATASET_DIR / "dental_panoramic_yolo"),
    ("ibrahimhamamci/DENTEX", DATASET_DIR / "dentex"),
]
for repo_id, local_dir in hf_datasets:
    try:
        print(f"  [DOWN] {repo_id} -> {local_dir}")
        snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(local_dir))
        print(f"  [OK]   Downloaded {repo_id}")
    except Exception as e:
        print(f"  [ERR]  {repo_id}: {e}")

print("\n=== Done ===")
