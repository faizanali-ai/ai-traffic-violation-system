"""Thread-safe model singletons, custom ONNX OCR reader, tracker reset, and label normalization."""

import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from app.config import (
    COCO_MODEL_PATH,
    CUSTOM_OCR_CONFIG_PATH,
    CUSTOM_OCR_ONNX_PATH,
    CUSTOM_TRAFFIC_MODEL_PATH,
    CUSTOM_VIOLATION_MODEL_PATH,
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


class CustomPlateOCRReader:
    """ONNX Runtime inference wrapper for fast-plate-ocr CCT checkpoints."""

    def __init__(
        self,
        onnx_path: str | Path,
        config_path: str | Path,
        *,
        session: Any = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.config_path = Path(config_path)
        cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        self.max_plate_slots = int(cfg.get("max_plate_slots", 10))
        self.alphabet = str(cfg.get("alphabet", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"))
        self.pad_char = str(cfg.get("pad_char", "_"))
        self.img_height = int(cfg.get("img_height", 70))
        self.img_width = int(cfg.get("img_width", 140))
        self.image_color_mode = str(cfg.get("image_color_mode", "rgb")).lower()

        if session is not None:
            self._session = session
        else:
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self.onnx_path), providers=["CPUExecutionProvider"]
            )
        in_meta = self._session.get_inputs()[0]
        self._input_name = in_meta.name
        self._input_shape = list(getattr(in_meta, "shape", []) or [])
        self._input_type = str(getattr(in_meta, "type", "tensor(uint8)")).lower()

    def _prepare_input(self, crop_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            crop_bgr, (self.img_width, self.img_height), interpolation=cv2.INTER_AREA
        )
        if self.image_color_mode == "grayscale":
            arr = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[..., None]
        else:
            arr = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        if len(self._input_shape) == 4 and self._input_shape[1] in (1, 3) and self._input_shape[-1] not in (1, 3):
            arr = np.transpose(arr, (2, 0, 1))
        batch = arr[None, ...]
        if "float" in self._input_type:
            return batch.astype(np.float32) / 255.0
        return batch.astype(np.uint8)

    def _decode_outputs(self, raw_out: np.ndarray) -> tuple[str, float]:
        arr = np.asarray(raw_out, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        elif arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.reshape(self.max_plate_slots, len(self.alphabet))
        elif arr.ndim == 1:
            arr = arr.reshape(self.max_plate_slots, len(self.alphabet))

        # Apply softmax if logits are unnormalized
        row_sums = arr.sum(axis=-1)
        if np.any(arr < 0.0) or np.any(arr > 1.0) or not np.allclose(row_sums, 1.0, atol=1e-2):
            shifted = arr - np.max(arr, axis=-1, keepdims=True)
            exp = np.exp(shifted)
            probs = exp / np.sum(exp, axis=-1, keepdims=True)
        else:
            probs = arr

        indices = np.argmax(probs, axis=-1)
        chars: list[str] = []
        confs: list[float] = []
        for slot_idx, ch_idx in enumerate(indices):
            ch = self.alphabet[int(ch_idx)] if int(ch_idx) < len(self.alphabet) else self.pad_char
            if ch != self.pad_char:
                chars.append(ch)
                confs.append(float(probs[slot_idx, int(ch_idx)]))
        text = "".join(chars)
        mean_conf = float(np.mean(confs)) if confs else 0.0
        return text, mean_conf

    def read_plate(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0:
            return "", 0.0
        inp = self._prepare_input(crop_bgr)
        outputs = self._session.run(None, {self._input_name: inp})
        return self._decode_outputs(outputs[0])

    def readtext(self, crop_bgr: np.ndarray, **_kwargs: Any) -> list[tuple[None, str, float]]:
        text, conf = self.read_plate(crop_bgr)
        return [(None, text, conf)] if text else []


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


def get_custom_violation_model():
    """Return custom 4-class YOLO26s detector if staged at CUSTOM_VIOLATION_MODEL_PATH, else None."""
    if not CUSTOM_VIOLATION_MODEL_PATH.is_file():
        return None
    return _get_yolo("custom_violation", CUSTOM_VIOLATION_MODEL_PATH)


def get_custom_traffic_model():
    """Prefer 100% custom 4-class violation model when present; otherwise use legacy checkpoint."""
    custom_v = get_custom_violation_model()
    if custom_v is not None:
        return custom_v
    return _get_yolo("custom_traffic", CUSTOM_TRAFFIC_MODEL_PATH)


def get_helmet_verify_model():
    """Return auxiliary helmet verifier only when custom 4-class detector is not active."""
    if CUSTOM_VIOLATION_MODEL_PATH.is_file():
        return None
    return _get_yolo("helmet_verify", HELMET_VERIFY_MODEL_PATH)


def get_plate_fallback_model():
    """Return auxiliary plate detector only when custom 4-class detector is not active."""
    if CUSTOM_VIOLATION_MODEL_PATH.is_file():
        return None
    return _get_yolo("plate_fallback", PLATE_FALLBACK_MODEL_PATH)


def get_custom_plate_ocr() -> CustomPlateOCRReader | None:
    """Return custom ONNX plate OCR reader when both ONNX and config YAML are present."""
    if not (CUSTOM_OCR_ONNX_PATH.is_file() and CUSTOM_OCR_CONFIG_PATH.is_file()):
        return None
    with _MODEL_LOCK:
        if "custom_ocr" not in _CACHE:
            _CACHE["custom_ocr"] = CustomPlateOCRReader(
                CUSTOM_OCR_ONNX_PATH, CUSTOM_OCR_CONFIG_PATH
            )
        return _CACHE["custom_ocr"]


def get_ocr_reader():
    """Prefer custom ONNX plate OCR when staged; otherwise fall back to EasyOCR."""
    custom_ocr = get_custom_plate_ocr()
    if custom_ocr is not None:
        return custom_ocr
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
