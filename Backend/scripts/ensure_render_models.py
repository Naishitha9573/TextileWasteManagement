"""Optionally prefetch the fabric checkpoint into the Hugging Face cache."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.services.fabric_classifier import FabricClassifier


checkpoint_path = FabricClassifier(load_model=False)._resolve_checkpoint_path()
print(f"Fabric checkpoint cached: {checkpoint_path}")
