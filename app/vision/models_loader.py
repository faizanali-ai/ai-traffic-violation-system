"""Thread-safe model singletons, tracker reset, and helmet label normalization."""

import re
import threading
from typing import Any

from app.config import (
    COCO_MODEL_PATH,
    CUSTOM_TRAFFIC_MODEL_PATH,
    HELMET_VERIFY_MODEL_PATH,
    PLATE_FALLBACK_MODEL_PATH,
)

_MODEL_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}
_HEAD_WORD_RE = re.compile(r"\bhead\b")


def classify_helmet_label(raw_label: str) -> str:
    """Normalize heterogeneous helmet model labels, checking negative terms first."""
    norm = raw_label.strip().lower().replace("-", " ").replace("_", " ")
    norm = " ".join(norm.split())
    if any(neg in norm for neg in ("without", "no helmet", "nohelmet")) or _HEAD_WORD_RE.search(
        norm
    ):
        return "no_helmet"
    if "helmet" in norm:
        return "helmet"
    return "unknown"


def _get_yolo(key: str, path: Any):
    with _MODEL_LOCK:
        if key not in _CACHE:
            from ultralytics import YOLO

            _CACHE[key] = YOLO(str(path))
        return _CACHE[key]


def get_coco_model():
    return _get_yolo("coco", COCO_MODEL_PATH)


def get_coco_image_model():
    """Separate predictor instance for single-image inference so video ByteTrack state is never touched."""
    return _get_yolo("coco_image", COCO_MODEL_PATH)


def get_custom_traffic_model():
    return _get_yolo("custom_traffic", CUSTOM_TRAFFIC_MODEL_PATH)


def get_helmet_verify_model():
    return _get_yolo("helmet_verify", HELMET_VERIFY_MODEL_PATH)


def get_plate_fallback_model():
    return _get_yolo("plate_fallback", PLATE_FALLBACK_MODEL_PATH)


def get_ocr_reader():
    with _MODEL_LOCK:
        if "ocr" not in _CACHE:
            import easyocr

            _CACHE["ocr"] = easyocr.Reader(["en"], gpu=False, verbose=False)
        return _CACHE["ocr"]


def reset_coco_tracker(model: Any = None) -> None:
    """Clear Ultralytics ByteTrack predictor state so track IDs never bleed across runs."""
    with _MODEL_LOCK:
        target = model or _CACHE.get("coco")
        if target is not None:
            target.predictor = None
