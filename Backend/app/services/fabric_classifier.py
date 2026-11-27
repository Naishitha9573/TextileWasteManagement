"""Real EfficientNet-B0 fabric classification service."""
from __future__ import annotations

print("[FABRIC] module import started", flush=True)

import json
import os
import threading
import traceback
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

try:
    print("[FABRIC] importing python-dotenv...", flush=True)
    from dotenv import load_dotenv

    print("[FABRIC] loading local environment file...", flush=True)
    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    print("[FABRIC] local environment file loaded", flush=True)
except ImportError:
    print("[FABRIC] python-dotenv unavailable; continuing", flush=True)
    pass


class ModelNotReadyError(RuntimeError):
    """Raised when the configured trained checkpoint is not available."""


MODEL_VERSION = "class_aware_finetune_v1"
print("[FABRIC] module imports completed", flush=True)


class FabricClassifier:
    """Loads the configured classifier once and performs deterministic inference."""

    def __init__(self, load_model: bool = True) -> None:
        print("[FABRIC] initializing classifier...", flush=True)
        self._torch: Any | None = None
        self._models: Any | None = None
        self._transforms: Any | None = None
        self._load_lock = threading.Lock()
        self._loading = False
        self.device: Any = "unloaded"
        self.model: Any | None = None
        self.class_names: list[str] = []
        self.checkpoint_source = "unresolved"
        self.load_stage = "not_started"
        self.checkpoint_path = os.getenv("FABRIC_MODEL_PATH", "").strip()
        print(f"[FABRIC] checkpoint path configured: {bool(self.checkpoint_path)}", flush=True)
        self.load_error: str | None = None
        self.transform: Any | None = None
        if load_model:
            self._load_runtime()

    def _huggingface_cache_dir(self) -> Path:
        cache_root = Path(os.getenv("HF_HOME", "/tmp/huggingface")).expanduser()
        return cache_root / "hub"

    def _remote_checkpoint_configured(self) -> bool:
        return all(
            os.getenv(name, "").strip()
            for name in ("HF_REPO_ID", "HF_MODEL_FILENAME")
        )

    def _configured_checkpoint_path(self) -> Path | None:
        if not self.checkpoint_path:
            return None

        checkpoint_path = Path(self.checkpoint_path)
        if checkpoint_path.is_absolute():
            return checkpoint_path if checkpoint_path.is_file() else None

        candidates = (
            Path.cwd() / checkpoint_path,
            Path(__file__).resolve().parents[3] / checkpoint_path,
            Path(__file__).resolve().parents[2] / checkpoint_path,
        )
        return next((path for path in candidates if path.is_file()), None)

    def _cached_huggingface_checkpoint(self) -> Path | None:
        repo_id = os.getenv("HF_REPO_ID", "").strip()
        filename = os.getenv("HF_MODEL_FILENAME", "").strip()
        if not repo_id or not filename:
            return None

        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            return None

        cached_path = try_to_load_from_cache(
            repo_id,
            filename,
            cache_dir=str(self._huggingface_cache_dir()),
        )
        if isinstance(cached_path, str) and Path(cached_path).is_file():
            return Path(cached_path)
        return None

    def _download_huggingface_checkpoint(self) -> Path:
        repo_id = os.getenv("HF_REPO_ID", "").strip()
        token = os.getenv("HF_TOKEN", "").strip() or None
        filename = os.getenv("HF_MODEL_FILENAME", "").strip()
        if not repo_id:
            raise RuntimeError("HF_REPO_ID is not configured")
        if not filename:
            raise RuntimeError("HF_MODEL_FILENAME is not configured")

        cache_dir = self._huggingface_cache_dir()
        try:
            from huggingface_hub import hf_hub_download

            cache_dir.mkdir(parents=True, exist_ok=True)
            print(
                f"[FABRIC] downloading checkpoint from Hugging Face "
                f"repo={repo_id} filename={filename} cache_dir={cache_dir} "
                f"token_configured={token is not None}",
                flush=True,
            )
            checkpoint_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                token=token,
                cache_dir=str(cache_dir),
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
            status = f" http_status={status_code}" if status_code is not None else ""
            print(
                f"[FABRIC] Hugging Face download failed "
                f"exception={type(exc).__name__}{status}",
                flush=True,
            )
            traceback.print_tb(exc.__traceback__)
            raise RuntimeError(
                f"Hugging Face checkpoint download failed ({type(exc).__name__})"
            ) from None

        print(f"[FABRIC] Hugging Face checkpoint cached: {checkpoint_path}", flush=True)
        return Path(checkpoint_path)

    def _resolve_checkpoint_path(self) -> Path:
        local_path = self._configured_checkpoint_path()
        if local_path is not None:
            self.checkpoint_source = "local"
            print("[FABRIC] using configured local checkpoint", flush=True)
            return local_path

        cached_path = self._cached_huggingface_checkpoint()
        if cached_path is not None:
            self.checkpoint_source = "huggingface_cache"
            print("[FABRIC] Hugging Face checkpoint cache hit", flush=True)
            return cached_path

        self.checkpoint_source = "huggingface"
        return self._download_huggingface_checkpoint()

    def _load_runtime(self) -> None:
        """Import ML dependencies and load the model only when inference requires it.

        Render Free has only 512 MB RAM, so importing PyTorch or constructing the
        EfficientNet model during FastAPI startup can terminate the service.
        """
        with self._load_lock:
            if self._torch is not None or self.load_error is not None:
                return
            self._loading = True
            try:
                self.load_stage = "importing_torch"
                print("[FABRIC] importing torch for inference...", flush=True)
                import torch
                from torchvision import models, transforms

                self._torch = torch
                self._models = models
                self._transforms = transforms
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                print(f"[FABRIC] device selected: {self.device}", flush=True)
                self.transform = transforms.Compose([
                    transforms.Resize(round(224 * 256 / 224)),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])
                self.load_stage = "loading_checkpoint"
                self._load()
                if self.is_ready:
                    self.load_stage = "loaded"
                print(f"[FABRIC] classifier load completed; ready={self.is_ready}", flush=True)
            except Exception as exc:
                self.model = None
                self.class_names = []
                failed_stage = self.load_stage
                self.load_stage = "failed"
                self.load_error = f"{type(exc).__name__}: {exc}"
                token = os.getenv("HF_TOKEN", "").strip()
                if token:
                    self.load_error = self.load_error.replace(token, "[REDACTED]")
                print(
                    f"[FABRIC] MODEL LOAD FAILED stage={failed_stage} "
                    f"error={self.load_error}",
                    flush=True,
                )
                traceback.print_tb(exc.__traceback__)
            finally:
                self._loading = False

    def _load(self) -> None:
        self.load_stage = "resolving_checkpoint"
        print(f"[FABRIC] resolving checkpoint path; cwd={Path.cwd()}", flush=True)
        checkpoint_path = self._resolve_checkpoint_path()
        self.checkpoint_path = str(checkpoint_path)
        print(
            f"[FABRIC] checkpoint path resolved: {checkpoint_path} "
            f"exists={checkpoint_path.is_file()} "
            f"size_bytes={checkpoint_path.stat().st_size if checkpoint_path.is_file() else 0}",
            flush=True,
        )
        if not checkpoint_path.is_file():
            self.load_error = "Configured fabric model checkpoint was not found"
            self.load_stage = "failed"
            print("[FABRIC] checkpoint file not found", flush=True)
            return

        self.load_stage = "resolving_class_mapping"
        class_names_candidates = (
            checkpoint_path.parent / "class_names.json",
            Path("/models/class_names.json"),
            Path(__file__).resolve().parents[3] / "models" / "class_names.json",
        )
        class_names_path = next(
            (path for path in class_names_candidates if path.is_file()),
            None,
        )
        print(
            f"[FABRIC] checking class mapping; exists={class_names_path is not None}",
            flush=True,
        )
        if class_names_path is None:
            raise FileNotFoundError("Fabric model class mapping was not found")
        try:
            self.load_stage = "loading_class_mapping"
            print("[FABRIC] loading class mapping...", flush=True)
            with class_names_path.open(encoding="utf-8") as handle:
                mapping: dict[str, str] = json.load(handle)
            print("[FABRIC] class mapping loaded", flush=True)
            self.load_stage = "deserializing_checkpoint"
            print("[FABRIC] loading checkpoint with torch.load...", flush=True)
            checkpoint = self._torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            print(
                f"[FABRIC] checkpoint loaded; type={type(checkpoint).__name__} "
                f"keys={list(checkpoint.keys()) if isinstance(checkpoint, dict) else 'state_dict'}",
                flush=True,
            )
            checkpoint_classes = checkpoint.get("class_names") if isinstance(checkpoint, dict) else None
            mapped_classes = [mapping[str(index)] for index in range(len(mapping))]
            if len(mapped_classes) != 9:
                raise ValueError(f"Expected 9 classes, got {len(mapped_classes)}")
            if checkpoint_classes is not None and [str(name) for name in checkpoint_classes] != mapped_classes:
                raise ValueError("Checkpoint and class mapping differ")
            self.class_names = [str(name) for name in (checkpoint_classes or mapped_classes)]
            state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            self.load_stage = "building_efficientnet_b0"
            print("[FABRIC] creating EfficientNet-B0...", flush=True)
            model = self._models.efficientnet_b0(weights=None)
            print("[FABRIC] EfficientNet-B0 created", flush=True)
            input_features = model.classifier[1].in_features
            model.classifier[1] = self._torch.nn.Linear(input_features, len(self.class_names))
            self.load_stage = "loading_state_dict"
            print("[FABRIC] loading checkpoint state dict...", flush=True)
            model.load_state_dict(state_dict)
            print("[FABRIC] checkpoint state dict loaded", flush=True)
            self.load_stage = "moving_model_to_device"
            print("[FABRIC] moving model to device...", flush=True)
            model = model.to(self.device)
            print("[FABRIC] model moved to device", flush=True)
            model.eval()
            print("[FABRIC] model set to evaluation mode", flush=True)
            self.load_stage = "validating_model"
            print("[FABRIC] validating EfficientNet-B0 output contract...", flush=True)
            sample_input = self._torch.zeros((1, 3, 224, 224), device=self.device)
            with self._torch.inference_mode():
                sample_logits = model(sample_input)
            expected_shape = (1, len(self.class_names))
            if tuple(sample_logits.shape) != expected_shape:
                raise ValueError(
                    f"Expected model output shape {expected_shape}, got {tuple(sample_logits.shape)}"
                )
            if not self._torch.isfinite(sample_logits).all().item():
                raise ValueError("Model validation produced non-finite logits")
            del sample_input, sample_logits
            self.model = model
            self.load_stage = "loaded"
            print("[FABRIC] EfficientNet-B0 output contract validated", flush=True)
            print(
                f"[FABRIC MODEL] architecture=EfficientNet-B0 "
                f"source={self.checkpoint_source} checkpoint={checkpoint_path.resolve()} "
                f"exists=True device={self.device} output_classes={len(self.class_names)} "
                f"mapping={list(enumerate(self.class_names))}",
                flush=True,
            )
        except Exception as exc:
            self.model = None
            self.class_names = []
            failed_stage = self.load_stage
            self.load_stage = "failed"
            self.load_error = f"{type(exc).__name__}: {exc}"
            token = os.getenv("HF_TOKEN", "").strip()
            if token:
                self.load_error = self.load_error.replace(token, "[REDACTED]")
            print(
                f"[FABRIC] MODEL LOAD FAILED stage={failed_stage} "
                f"error={self.load_error}",
                flush=True,
            )
            traceback.print_tb(exc.__traceback__)

    def checkpoint_exists(self) -> bool:
        return (
            self._configured_checkpoint_path() is not None
            or self._cached_huggingface_checkpoint() is not None
        )

    @property
    def is_ready(self) -> bool:
        return self.model is not None and len(self.class_names) > 0

    def health(self) -> dict[str, Any]:
        has_file = self.checkpoint_exists()
        remote_configured = self._remote_checkpoint_configured()
        if self.is_ready:
            model_status = "loaded"
        elif self.load_error:
            model_status = "load_failed"
        elif self._loading:
            model_status = "loading"
        elif has_file or remote_configured:
            model_status = "deferred"
        else:
            model_status = "checkpoint_missing"
        return {
            "status": "ok",
            "model_status": model_status,
            "model_loaded": self.is_ready,
            "model_available": self.is_ready or (has_file and not self.load_error),
            "checkpoint_available": has_file,
            "checkpoint_source_configured": bool(self.checkpoint_path) or remote_configured,
            "remote_checkpoint_configured": remote_configured,
            "checkpoint_source": self.checkpoint_source,
            "load_stage": self.load_stage,
            "model_name": "EfficientNet-B0",
            "device": str(self.device),
            "num_classes": len(self.class_names) if self.is_ready else 9,
            "error": (
                "Model initialization failed; see server logs"
                if self.load_error
                else None
            ),
        }

    def predict(self, image: Image.Image) -> dict[str, Any]:
        self._load_runtime()
        if not self.is_ready:
            raise ModelNotReadyError(self.load_error or "Fabric classification model is not available yet.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with self._torch.inference_mode():
            logits = self.model(tensor)[0]
            probabilities = self._torch.softmax(logits, dim=0)
            values, indices = self._torch.topk(probabilities, k=min(3, len(self.class_names)))
        top_predictions = [
            {"class_name": self.class_names[int(index)], "confidence": float(value)}
            for value, index in zip(values.cpu(), indices.cpu())
        ]
        all_probabilities = {
            self.class_names[index]: float(probability)
            for index, probability in enumerate(probabilities.cpu())
        }
        print(f"[FABRIC INFERENCE] tensor_shape={tuple(tensor.shape)} logits={logits.detach().cpu().tolist()} probabilities={probabilities.detach().cpu().tolist()} top3={top_predictions}")
        return {
            "success": True,
            "prediction": top_predictions[0],
            "top_predictions": top_predictions,
            "probabilities": all_probabilities,
            "model": {
                "name": "EfficientNet-B0",
                "version": MODEL_VERSION,
                "architecture": "EfficientNet-B0",
                "num_classes": len(self.class_names),
                "classes": list(self.class_names),
                "status": "AVAILABLE",
                "device": str(self.device),
            },
        }


_classifier: FabricClassifier | None = None
_classifier_lock = threading.Lock()


def get_fabric_classifier(load_model: bool = True) -> FabricClassifier:
    global _classifier
    with _classifier_lock:
        if _classifier is None:
            _classifier = FabricClassifier(load_model=False)
        classifier = _classifier
    if load_model:
        classifier._load_runtime()
    return classifier


print("[FABRIC] module import completed", flush=True)
