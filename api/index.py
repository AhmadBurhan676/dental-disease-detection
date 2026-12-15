"""
Vercel Serverless Function entrypoint for DentalVision AI FastAPI backend.
Exports the FastAPI `app` instance from backend/app.py — no simulated or mock logic.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app import app  # noqa: E402, F401
