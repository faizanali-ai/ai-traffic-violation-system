"""Automatic Number Plate Recognition with anti-fabrication validation."""

import logging
import re
import time
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
import requests

_LOGGER = logging.getLogger(__name__)
_PLATE_ALNUM_RE = re.compile(r"[^A-Z0-9]")
_PLATE_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def clean_plate_text(raw_text: str) -> str:
    """Normalize OCR string to uppercase alphanumeric characters."""
    return _PLATE_ALNUM_RE.sub("", raw_text.upper())


def validate_plate_text(
    raw_text: str, confidence: float, min_conf: float = 0.35
) -> tuple[str, float]:
    """Anti-fabrication gate: reject weak or noisy OCR strings as 'Not Recognized'."""
    cleaned = clean_plate_text(raw_text)
    if confidence < min_conf:
        return ("Not Recognized", 0.0)
    if not (4 <= len(cleaned) <= 12):
        return ("Not Recognized", 0.0)
    has_alpha = any(ch.isalpha() for ch in cleaned)
    has_digit = any(ch.isdigit() for ch in cleaned)
    if not (has_alpha and has_digit):
        return ("Not Recognized", 0.0)
    return (cleaned, float(round(confidence, 4)))


def preprocess_plate_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Upscale 2.5x and apply LAB CLAHE + mild sharpening for small/dim plates."""
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr
    upscaled = cv2.resize(crop_bgr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(enhanced, -1, kernel)


def _clip_crop(img: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(round(box[0]))))
    y1 = max(0, min(h - 1, int(round(box[1]))))
    x2 = max(0, min(w, int(round(box[2]))))
    y2 = max(0, min(h, int(round(box[3]))))
    if x2 - x1 < 8 or y2 - y1 < 6:
        return None
    return img[y1:y2, x1:x2]


def _call_plate_recognizer_api(crop_bgr: np.ndarray, api_key: str) -> tuple[str, float] | None:
    if not api_key:
        return None
    ok, encoded = cv2.imencode(".jpg", crop_bgr)
    if not ok:
        return None
    try:
        resp = requests.post(
            "https://api.platerecognizer.com/v1/plate-reader/",
            files={"upload": ("plate.jpg", encoded.tobytes(), "image/jpeg")},
            headers={"Authorization": f"Token {api_key}"},
            timeout=5,
        )
        if resp.status_code != 200:
            _LOGGER.warning("Plate Recognizer API returned HTTP %s", resp.status_code)
            return None
        results = resp.json().get("results") or []
        if not results:
            return None
        top = results[0]
        return str(top.get("plate", "")), float(top.get("score", 0.0))
    except Exception as exc:
        _LOGGER.warning("Plate Recognizer API call failed: %s", exc)
        return None


def recognize_plate(
    vehicle_crop_bgr: np.ndarray,
    *,
    plate_boxes: list[Sequence[float]] | None = None,
    ocr_reader: Any = None,
    fallback_plate_model: Any = None,
    api_key: str = "",
) -> dict:
    """Locate number plate (train2 -> Koushim fallback -> lower ROI) and run validated OCR."""
    t0 = time.perf_counter()
    if vehicle_crop_bgr is None or vehicle_crop_bgr.size == 0:
        return {
            "plate_text": "Not Recognized",
            "ocr_confidence": 0.0,
            "plate_crop_bgr": None,
            "plate_bbox": None,
            "latency_ms": 0.0,
        }

    chosen_box: list[int] | None = None
    if plate_boxes:
        best_b = max(
            plate_boxes, key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        )
        chosen_box = [int(round(v)) for v in best_b]
    elif fallback_plate_model is not None:
        preds = fallback_plate_model(vehicle_crop_bgr, conf=0.25, verbose=False)
        if preds and len(preds[0].boxes) > 0:
            xyxy = preds[0].boxes.xyxy.cpu().numpy()
            confs = preds[0].boxes.conf.cpu().numpy()
            best_idx = int(np.argmax(confs))
            chosen_box = [int(round(v)) for v in xyxy[best_idx]]

    if chosen_box is None:
        vh, vw = vehicle_crop_bgr.shape[:2]
        chosen_box = [int(vw * 0.15), int(vh * 0.55), int(vw * 0.85), int(vh * 0.95)]

    plate_crop = _clip_crop(vehicle_crop_bgr, chosen_box)
    if plate_crop is None:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "plate_text": "Not Recognized",
            "ocr_confidence": 0.0,
            "plate_crop_bgr": None,
            "plate_bbox": chosen_box,
            "latency_ms": round(latency_ms, 2),
        }

    processed = preprocess_plate_crop(plate_crop)
    raw_text, raw_conf = "", 0.0

    api_res = _call_plate_recognizer_api(processed, api_key)
    if api_res is not None:
        raw_text, raw_conf = api_res
    elif ocr_reader is not None:
        try:
            ocr_hits = ocr_reader.readtext(processed, allowlist=_PLATE_ALLOWLIST)
        except TypeError:
            ocr_hits = ocr_reader.readtext(processed)
        if ocr_hits:
            best_text = "".join(hit[1] for hit in ocr_hits)
            best_conf = float(np.mean([float(hit[2]) for hit in ocr_hits]))
            raw_text, raw_conf = best_text, best_conf

    plate_text, ocr_conf = validate_plate_text(raw_text, raw_conf)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "plate_text": plate_text,
        "ocr_confidence": ocr_conf,
        "plate_crop_bgr": plate_crop,
        "plate_bbox": chosen_box,
        "latency_ms": round(latency_ms, 2),
    }
