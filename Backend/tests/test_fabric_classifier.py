"""Tests for the real EfficientNet fabric inference contract."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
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


def test_huggingface_checkpoint_uses_configured_private_repo_and_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    token = "hf_test_secret_not_for_logs"
    monkeypatch.delenv("FABRIC_MODEL_PATH", raising=False)
    monkeypatch.setenv("HF_REPO_ID", "Naishitha12/model")
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setenv("HF_MODEL_FILENAME", "checkpoint.pth")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    cached_checkpoint = tmp_path / "hub" / "checkpoint.pth"
    cached_checkpoint.parent.mkdir(parents=True)
    cached_checkpoint.write_bytes(b"checkpoint")
    call = {}

    def fake_download(**kwargs: str) -> str:
        call.update(kwargs)
        return str(cached_checkpoint)

    fake_hub = SimpleNamespace(
        hf_hub_download=fake_download,
        try_to_load_from_cache=lambda repo_id, filename, cache_dir=None: None,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    classifier = FabricClassifier(load_model=False)
    result = classifier._resolve_checkpoint_path()
    logs = capsys.readouterr()

    assert result == cached_checkpoint
    assert call["repo_id"] == "Naishitha12/model"
    assert call["filename"] == "checkpoint.pth"
    assert call["token"] == token
    assert call["cache_dir"] == str(tmp_path / "hub")
    assert token not in logs.out
    assert token not in logs.err


def test_public_huggingface_repository_does_not_require_a_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FABRIC_MODEL_PATH", raising=False)
    monkeypatch.setenv("HF_REPO_ID", "Naishitha12/model")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_MODEL_FILENAME", "checkpoint.pth")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    cached_checkpoint = tmp_path / "hub" / "checkpoint.pth"
    cached_checkpoint.parent.mkdir(parents=True)
    cached_checkpoint.write_bytes(b"checkpoint")
    call = {}

    def fake_download(**kwargs: str | None) -> str:
        call.update(kwargs)
        return str(cached_checkpoint)

    fake_hub = SimpleNamespace(
        hf_hub_download=fake_download,
        try_to_load_from_cache=lambda repo_id, filename, cache_dir=None: None,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    classifier = FabricClassifier(load_model=False)
    assert classifier._resolve_checkpoint_path() == cached_checkpoint
    assert call["token"] is None


def test_huggingface_download_errors_never_log_the_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    token = "hf_test_secret_not_for_logs"
    monkeypatch.delenv("FABRIC_MODEL_PATH", raising=False)
    monkeypatch.setenv("HF_REPO_ID", "Naishitha12/model")
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setenv("HF_MODEL_FILENAME", "checkpoint.pth")
    monkeypatch.setenv("HF_HOME", str(tmp_path))

    class UnauthorizedDownloadError(Exception):
        response = SimpleNamespace(status_code=401)

    def fail_download(**kwargs: str | None) -> str:
        raise UnauthorizedDownloadError(f"invalid bearer {kwargs['token']}")

    fake_hub = SimpleNamespace(
        hf_hub_download=fail_download,
        try_to_load_from_cache=lambda repo_id, filename, cache_dir=None: None,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    classifier = FabricClassifier(load_model=False)
    with pytest.raises(RuntimeError, match="Hugging Face checkpoint download failed"):
        classifier._resolve_checkpoint_path()
    logs = capsys.readouterr()

    assert "exception=UnauthorizedDownloadError http_status=401" in logs.out
    assert token not in logs.out
    assert token not in logs.err


def test_health_reports_huggingface_source_without_claiming_model_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("FABRIC_MODEL_PATH", raising=False)
    monkeypatch.setenv("HF_REPO_ID", "Naishitha12/model")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_MODEL_FILENAME", "checkpoint.pth")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    fake_hub = SimpleNamespace(
        try_to_load_from_cache=lambda repo_id, filename, cache_dir=None: None,
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    classifier = FabricClassifier(load_model=False)
    health = classifier.health()

    assert health["model_loaded"] is False
    assert health["model_status"] == "deferred"
    assert health["checkpoint_available"] is False
    assert health["remote_checkpoint_configured"] is True
    assert health["device"] == "unloaded"
    assert "token" not in repr(health).lower()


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
    health = classifier.health()
    assert health["model_loaded"] is True
    assert health["model_status"] == "loaded"
    assert health["device"] == str(classifier.device)
    if not classifier._torch.cuda.is_available():
        assert str(classifier.device) == "cpu"
