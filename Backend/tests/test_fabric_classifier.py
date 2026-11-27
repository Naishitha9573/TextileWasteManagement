"""Tests for the real EfficientNet fabric inference contract."""
from __future__ import annotations

import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import pytest
from PIL import Image

import app.services.fabric_classifier as fabric_classifier
from app.services.fabric_classifier import FabricClassifier


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "best_efficientnet_b0_class_aware_finetune_v1.pth"
SAMPLE = next((path for path in (ROOT / "dataset" / "processed" / "fabric_9class" / "test").rglob("*") if path.is_file()), None)


def test_classifier_status_does_not_load_model_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fabric_classifier, "_classifier", None)

    def fail_if_loaded(self: FabricClassifier) -> None:
        pytest.fail("Status check should not load the ML runtime")

    monkeypatch.setattr(FabricClassifier, "_load_runtime", fail_if_loaded)
    classifier = fabric_classifier.get_fabric_classifier(load_model=False)

    assert classifier.health()["model_loaded"] is False
    assert classifier.health()["model_status"] in {"deferred", "checkpoint_missing"}


def test_concurrent_first_access_uses_one_classifier_and_one_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fabric_classifier, "_classifier", None)
    load_count = 0
    count_lock = threading.Lock()

    def fake_load_model(self: FabricClassifier) -> None:
        nonlocal load_count
        with count_lock:
            load_count += 1
        time.sleep(0.02)
        self.model = object()
        self.class_names = [
            "Cotton", "Denim", "Fleece", "Nylon", "Polyester",
            "Silk", "Terrycloth", "Viscose", "Wool",
        ]

    monkeypatch.setattr(FabricClassifier, "_load", fake_load_model)
    with ThreadPoolExecutor(max_workers=4) as executor:
        classifiers = list(executor.map(lambda _: fabric_classifier.get_fabric_classifier(), range(8)))

    assert all(classifier is classifiers[0] for classifier in classifiers)
    assert load_count == 1


@pytest.mark.skipif(not CHECKPOINT.is_file() or SAMPLE is None, reason="trained checkpoint or test image is not available")
def test_real_efficientnet_inference() -> None:
    os.environ["FABRIC_MODEL_PATH"] = str(CHECKPOINT)
    classifier = FabricClassifier()
    assert classifier.is_ready
    assert len(classifier.class_names) == 9
    assert classifier.class_names == [
        "Cotton", "Denim", "Fleece", "Nylon", "Polyester",
        "Silk", "Terrycloth", "Viscose", "Wool",
    ]
    assert classifier.transform.transforms[0].size == 256
    assert classifier.transform.transforms[1].size == (224, 224)
    with Image.open(SAMPLE) as image:
        result = classifier.predict(image)
    probabilities = [item["confidence"] for item in result["top_predictions"]]
    assert len(result["top_predictions"]) == 3
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(0.0 <= value <= 1.0 for value in probabilities)
    assert all(item["class_name"] in classifier.class_names for item in result["top_predictions"])
    assert len(result["probabilities"]) == 9
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert result["model"]["version"] == "class_aware_finetune_v1"
    assert result["model"]["architecture"] == "EfficientNet-B0"
