"""Public AI helpers, imported on demand to keep API startup lightweight."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "DatasetManager": (".dataset_manager", "DatasetManager"),
    "DatasetPreprocessor": (".dataset_preprocessor", "DatasetPreprocessor"),
    "TrainingPipeline": (".train", "TrainingPipeline"),
    "Predictor": (".predict", "Predictor"),
    "Evaluator": (".evaluate", "Evaluator"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value
