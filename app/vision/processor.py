"""Backward-compatible facade re-exporting vision pipeline modules and hooks."""

from app.config import PLATE_RECOGNIZER_API_KEY, VIDEOS_DIR
from app.vision.benchmark import run_dataset_benchmark
from app.vision.image_pipeline import process_single_image
from app.vision.job_manager import JobManager
from app.vision.models_loader import (
    get_coco_image_model,
    get_coco_model,
    get_custom_traffic_model,
    get_helmet_verify_model,
    get_ocr_reader,
    get_plate_fallback_model,
    reset_coco_tracker,
)
from app.vision.persistence_bridge import (
    _compute_file_hash,
    _map_frame_plates_to_veh_crop,
    _persist_violation,
)
from app.vision.pipeline_common import format_vehicle_id as _format_vehicle_id
from app.vision.pipeline_common import resize_to_max_edge as _resize_to_max_edge
from app.vision.video_pipeline import (
    extract_video_calibration_frame,
    generate_synthetic_test_video,
    process_video,
)

__all__ = [
    "JobManager",
    "PLATE_RECOGNIZER_API_KEY",
    "VIDEOS_DIR",
    "_compute_file_hash",
    "_format_vehicle_id",
    "_map_frame_plates_to_veh_crop",
    "_persist_violation",
    "_resize_to_max_edge",
    "extract_video_calibration_frame",
    "generate_synthetic_test_video",
    "get_coco_image_model",
    "get_coco_model",
    "get_custom_traffic_model",
    "get_helmet_verify_model",
    "get_ocr_reader",
    "get_plate_fallback_model",
    "process_single_image",
    "process_video",
    "reset_coco_tracker",
    "run_dataset_benchmark",
]
