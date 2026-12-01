"""Central configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = DATA_DIR / "models"
VIDEOS_DIR = DATA_DIR / "videos"
EVIDENCE_DIR = DATA_DIR / "evidence"
CLIPS_DIR = DATA_DIR / "clips"
PLATES_DIR = DATA_DIR / "plates"
BENCHMARK_TEST_DIR = Path(
    os.getenv("BENCHMARK_TEST_DIR", str(DATA_DIR / "benchmark_test"))
)
DATASET_DIR = Path(os.getenv("DATASET_DIR", str(DATA_DIR / "dataset")))
TRAIN2_METRICS_DIR = MODELS_DIR / "train2_metrics"

for directory in (DATA_DIR, MODELS_DIR, VIDEOS_DIR, EVIDENCE_DIR, CLIPS_DIR, PLATES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'traffic_violations.db'}")
TARGET_ANALYSIS_FPS = float(os.getenv("TARGET_ANALYSIS_FPS", "10"))
MAX_FRAME_EDGE = int(os.getenv("MAX_FRAME_EDGE", "1280"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.4"))
CAMERA_ID = os.getenv("CAMERA_ID", "CAM_01")
CAMERA_LOCATION = os.getenv("CAMERA_LOCATION", "Main_Junction")
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "30"))

# Staged model weights & tracker config
COCO_MODEL_PATH = Path(os.getenv("COCO_MODEL_PATH", str(MODELS_DIR / "yolo26s.pt")))
TRACKER_CONFIG = Path(
    os.getenv("TRACKER_CONFIG", str(BASE_DIR / "app" / "vision" / "botsort_traffic.yaml"))
)
CUSTOM_VIOLATION_MODEL_PATH = Path(
    os.getenv("CUSTOM_VIOLATION_MODEL_PATH", str(MODELS_DIR / "custom_violation_yolo26s.pt"))
)
CUSTOM_OCR_ONNX_PATH = Path(
    os.getenv("CUSTOM_OCR_ONNX_PATH", str(MODELS_DIR / "custom_indian_plate_ocr.onnx"))
)
CUSTOM_OCR_CONFIG_PATH = Path(
    os.getenv("CUSTOM_OCR_CONFIG_PATH", str(MODELS_DIR / "plate_config.yaml"))
)
CUSTOM_TRAFFIC_MODEL_PATH = Path(
    os.getenv("CUSTOM_TRAFFIC_MODEL_PATH", str(MODELS_DIR / "traffic_helmet_plate.pt"))
)
HELMET_VERIFY_MODEL_PATH = Path(
    os.getenv("HELMET_VERIFY_MODEL_PATH", str(MODELS_DIR / "helmet_verify.pt"))
)
PLATE_FALLBACK_MODEL_PATH = Path(
    os.getenv("PLATE_FALLBACK_MODEL_PATH", str(MODELS_DIR / "plate_fallback.pt"))
)

PLATE_RECOGNIZER_API_KEY = os.getenv("PLATE_RECOGNIZER_API_KEY", "")
