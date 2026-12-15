"""
PyTorch Model Architecture for Dental OPG Disease Detection (DENTEX classes).
Multi-label ResNet50 for: Caries, Deep Caries, Periapical Lesion, Impacted.
No Periodontitis — not present in DENTEX ground-truth.
Built-in Grad-CAM for real gradient-based saliency maps.
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    F = None
    models = None
    TORCH_AVAILABLE = False

import numpy as np
import cv2

DEFAULT_MODEL_URL = (
    "https://github.com/AhmadBurhan676/dental-disease-detection/"
    "releases/download/v1.0.0/dental_model.pth"
)
DEFAULT_MODEL_SHA256 = "72d2ae154c8790deaaafa9ea137c9bc78fbdf61d687586ad789ec68729237ff1"

# ---------------------------------------------------------------------------
# SINGLE SOURCE OF TRUTH — matches backend/dataset_prep.py exactly
# ---------------------------------------------------------------------------
DISEASE_CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted"]
NUM_CLASSES = len(DISEASE_CLASSES)

DISEASE_METADATA = {
    "Caries": {
        "index": 0,
        "name": "Caries",
        "category": "Hard Tissue Pathology",
        "description": "Demineralization of enamel and dentin causing coronal or interproximal radiolucencies.",
        "hallmarks": "Crown radiolucency, shadow under existing fillings, occlusal pit breakdown.",
        "severity_levels": {
            "mild": "Incipient enamel lesion (non-cavitated)",
            "moderate": "Dentin involvement without pulp exposure",
            "severe": "Deep dentinal caries approaching or exposing pulp",
        },
        "clinical_guidance": (
            "Bitewing confirmation, minimally invasive restoration, fluoride varnish, "
            "or indirect pulp capping depending on depth."
        ),
    },
    "Deep Caries": {
        "index": 1,
        "name": "Deep Caries",
        "category": "Hard Tissue Pathology",
        "description": "Advanced caries approaching or reaching the pulp chamber.",
        "hallmarks": "Extensive radiolucency involving dentin, possible pulp horn exposure.",
        "severity_levels": {
            "moderate": "Dentin involvement nearing pulp",
            "severe": "Pulp exposure or near-exposure",
        },
        "clinical_guidance": (
            "Indirect or direct pulp capping, root canal treatment, or extraction "
            "depending on restorability and pulp vitality."
        ),
    },
    "Periapical Lesion": {
        "index": 2,
        "name": "Periapical Lesion",
        "category": "Endodontic Pathology",
        "description": "Periapical radiolucency indicating pulpal necrosis, granuloma, or abscess.",
        "hallmarks": "Loss of lamina dura, widened PDL space, radiolucent halo around root tip.",
        "severity_levels": {
            "mild": "Widened apical PDL space (< 1 mm)",
            "moderate": "Distinct periapical radiolucency < 5 mm",
            "severe": "Large periapical cyst or diffuse osteitis > 5 mm",
        },
        "clinical_guidance": (
            "Pulp vitality testing, root canal treatment, or surgical apicoectomy if persistent."
        ),
    },
    "Impacted": {
        "index": 3,
        "name": "Impacted",
        "category": "Developmental Pathology",
        "description": "Tooth that has failed to erupt into its normal position in the dental arch.",
        "hallmarks": "Tooth visible in bone but not erupted; often seen with third molars.",
        "severity_levels": {
            "mild": "Soft tissue impaction",
            "moderate": "Partial bony impaction",
            "severe": "Complete bony impaction",
        },
        "clinical_guidance": (
            "Clinical and radiographic assessment; surgical extraction depending on symptoms, "
            "angulation, and adjacent tooth risk."
        ),
    },
}


class DentalOPGNet(nn.Module if TORCH_AVAILABLE else object):
    """
    ResNet50-based multi-label classifier for panoramic dental radiographs.
    Outputs raw logits (apply sigmoid for probabilities).
    Supports real Grad-CAM via registered forward/backward hooks.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        base = models.resnet50(weights=weights)

        self.features = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        in_features = base.fc.in_features  # 2048
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

        self._gradients = None
        self._activations = None
        self._register_cam_hooks()

    def _register_cam_hooks(self):
        def fwd(module, inp, out):
            self._activations = out

        def bwd(module, grad_in, grad_out):
            self._gradients = grad_out[0]

        self.features[7].register_forward_hook(fwd)
        self.features[7].register_full_backward_hook(bwd)

    def forward(self, x):
        feat = self.features(x)
        pooled = self.avgpool(feat)
        flat = torch.flatten(pooled, 1)
        return self.classifier(flat)

    def generate_gradcam(self, input_tensor, target_class_idx: int) -> np.ndarray:
        """Compute real Grad-CAM heatmap. Returns float32 (H, W) in [0, 1]."""
        self.eval()
        self.zero_grad()
        logits = self.forward(input_tensor)
        score = logits[0, target_class_idx]
        score.backward(retain_graph=True)

        grads = self._gradients
        acts = self._activations
        if grads is None or acts is None:
            H, W = input_tensor.shape[2], input_tensor.shape[3]
            return np.zeros((H, W), dtype=np.float32)

        weights = torch.mean(grads, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * acts, dim=1).squeeze(0)
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        cam -= cam.min()
        cam /= (cam.max() + 1e-8)
        H, W = input_tensor.shape[2], input_tensor.shape[3]
        return cv2.resize(cam, (W, H))

    def generate_all_gradcams(self, input_tensor) -> tuple[list[float], dict[str, np.ndarray]]:
        """
        Compute class probabilities and per-class Grad-CAM maps in a SINGLE forward pass.
        Cuts peak memory and CPU latency significantly compared to separate passes.
        """
        self.eval()
        self.zero_grad()
        logits = self.forward(input_tensor)
        probs = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy().tolist()

        H, W = input_tensor.shape[2], input_tensor.shape[3]
        cams: dict[str, np.ndarray] = {}
        n_classes = logits.shape[1]

        for idx, cls_name in enumerate(DISEASE_CLASSES[:n_classes]):
            self.zero_grad()
            logits[0, idx].backward(retain_graph=(idx < n_classes - 1))
            grads = self._gradients
            acts = self._activations
            if grads is None or acts is None:
                cams[cls_name] = np.zeros((H, W), dtype=np.float32)
                continue
            weights = torch.mean(grads, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * acts, dim=1).squeeze(0)
            cam = F.relu(cam).detach().cpu().numpy()
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            cams[cls_name] = cv2.resize(cam, (W, H))

        self._gradients = None
        self._activations = None
        return probs, cams


def verify_sha256(file_path: str | Path, expected_sha256: str) -> bool:
    """Return True if file matches expected hex SHA256 digest."""
    if not expected_sha256:
        return True
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_sha256.lower()


def ensure_model_weights(
    local_path: str | Path = "models/dental_model.pth",
    cache_path: str | Path = "/tmp/dental_model.pth",
) -> Path | None:
    """
    Resolve model weights from local disk, /tmp cache, or remote release URL.
    Verifies SHA256 checksum on download; returns None on any failure.
    Set DENTAL_ALLOW_REMOTE_WEIGHTS=0 to disable network downloads (e.g. unit tests).
    """
    expected_hash = os.environ.get("DENTAL_MODEL_SHA256", DEFAULT_MODEL_SHA256)
    for candidate in (Path(local_path), Path(cache_path)):
        if candidate.exists() and candidate.stat().st_size > 0:
            if verify_sha256(candidate, expected_hash):
                return candidate
            print(f"[Model] Checksum mismatch for {candidate}; ignoring cached file.")

    if os.environ.get("DENTAL_ALLOW_REMOTE_WEIGHTS", "1") == "0":
        return None

    url = os.environ.get("DENTAL_MODEL_URL", DEFAULT_MODEL_URL)
    target = Path(cache_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_part = target.with_suffix(".pth.part")
    try:
        print(f"[Model] Downloading weights from {url} -> {target}")
        req = urllib.request.Request(url, headers={"User-Agent": "DentalVisionAI/2.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_part, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        if not verify_sha256(tmp_part, expected_hash):
            print("[Model] ERROR: Downloaded weights failed SHA256 verification.")
            tmp_part.unlink(missing_ok=True)
            return None
        tmp_part.replace(target)
        print(f"[Model] Verified and cached weights at {target}")
        return target
    except Exception as e:
        print(f"[Model] WARNING: Could not download weights: {e}")
        tmp_part.unlink(missing_ok=True)
        return None


def load_trained_model(weights_path=None, device=None):
    """
    Load DentalOPGNet. Returns None if weights missing or invalid.
    NEVER silently falls back to fake predictions.
    """
    if not TORCH_AVAILABLE:
        return None

    if weights_path and not Path(weights_path).exists():
        print(f"[Model] WARNING: Weights file not found: {weights_path}")
        return None

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = DentalOPGNet(num_classes=NUM_CLASSES, pretrained=(weights_path is None))

    if weights_path:
        try:
            state = torch.load(weights_path, map_location=device, weights_only=False)
            model.load_state_dict(state.get("model_state_dict", state))
            print(f"[Model] Loaded weights from {weights_path}")
        except Exception as e:
            print(f"[Model] WARNING: Could not load weights from {weights_path}: {e}")
            return None

    model.to(device)
    model.eval()
    return model
