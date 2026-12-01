"""Bridge between vision detections, ANPR recognition, evidence artifacts, and SQLite DB."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import Engine

from app.config import PLATE_RECOGNIZER_API_KEY
from app.db.database import (
    EVENT_ID_LOCK,
    _compute_file_sha256,
    create_violation_with_evidence,
    get_session,
    next_event_id,
    resolve_duplicate_violation,
    upsert_vehicle,
)
from app.db.models import Evidence, utcnow_naive
from app.vision.anpr import recognize_plate
from app.vision.associator import _person_fits_motorcycle
from app.vision.evidence import (
    apply_privacy_blur,
    draw_annotations,
    encode_evidence_clip_for_event,
    save_evidence_artifacts,
)
from app.vision.pipeline_common import get_proc_hook


def _compute_file_hash(path: Path) -> str:
    """Fast content fingerprint (size + head/tail chunks) for deduplicating re-analyzed media."""
    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(str(size).encode("utf-8"))
    chunk = 1024 * 1024
    with path.open("rb") as f:
        h.update(f.read(chunk))
        if size > chunk:
            f.seek(max(0, size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:24]


def _map_frame_plates_to_veh_crop(
    plate_entry: tuple[int, list[list[float]]] | None,
    target_frame_idx: int,
    veh_bbox: list[float],
) -> list[list[float]] | None:
    """Translate frame-coord plate boxes into veh_bbox-local coordinates when frames match."""
    if not plate_entry:
        return None
    p_frame_idx, frame_boxes = plate_entry
    if p_frame_idx != target_frame_idx or not frame_boxes:
        return None
    vx1, vy1, vx2, vy2 = veh_bbox
    vw, vh = max(1.0, vx2 - vx1), max(1.0, vy2 - vy1)
    mapped: list[list[float]] = []
    for fx1, fy1, fx2, fy2 in frame_boxes:
        lx1 = max(0.0, fx1 - vx1)
        ly1 = max(0.0, fy1 - vy1)
        lx2 = min(vw, fx2 - vx1)
        ly2 = min(vh, fy2 - vy1)
        if lx2 - lx1 >= 8.0 and ly2 - ly1 >= 6.0:
            mapped.append([lx1, ly1, lx2, ly2])
    return mapped or None


def _run_best_anpr(
    *,
    best_entry: dict | None,
    best_plate_entry: dict | None,
    fallback_frame: np.ndarray,
    fallback_bbox: list[float],
    fallback_frame_idx: int,
    plate_entry: tuple[int, list[list[float]]] | None,
    ocr_reader: Any,
    fallback_plate_model: Any,
) -> dict:
    """Run ANPR preferring frames that have confirmed plate detections."""
    anpr_source = best_entry
    if (
        best_plate_entry is not None
        and best_plate_entry.get("plate_boxes")
        and not (best_entry and best_entry.get("plate_boxes"))
    ):
        anpr_source = best_plate_entry

    raw_frame = anpr_source["raw_frame"] if anpr_source else fallback_frame
    veh_bbox = anpr_source["bbox"] if anpr_source else fallback_bbox
    target_frame_idx = anpr_source["frame_idx"] if anpr_source else fallback_frame_idx
    veh_crop = anpr_source["crop_bgr"] if anpr_source else None
    if veh_crop is None or veh_crop.size == 0:
        x1, y1, x2, y2 = [max(0, round(v)) for v in veh_bbox]
        veh_crop = raw_frame[y1:y2, x1:x2]

    entry_plates = anpr_source.get("plate_boxes") if anpr_source else None
    effective_plate_entry = (target_frame_idx, entry_plates) if entry_plates else plate_entry
    local_plates = _map_frame_plates_to_veh_crop(
        effective_plate_entry, target_frame_idx, veh_bbox
    )
    api_key = get_proc_hook("PLATE_RECOGNIZER_API_KEY", PLATE_RECOGNIZER_API_KEY)
    return recognize_plate(
        veh_crop,
        plate_boxes=local_plates,
        ocr_reader=ocr_reader,
        fallback_plate_model=fallback_plate_model,
        api_key=api_key,
    )


def _persist_violation(
    *,
    engine: Engine,
    run_id: int | None,
    camera_id: str,
    vehicle_id: str,
    vehicle_type: str,
    violation_type: str,
    confidence_score: float,
    rider_count: int | None,
    best_entry: dict | None,
    fallback_frame: np.ndarray,
    fallback_bbox: list[float],
    fallback_frame_idx: int,
    plate_entry: tuple[int, list[list[float]]] | None,
    rolling_frames: list[np.ndarray],
    fps: float,
    privacy_blur: bool,
    blur_boxes: list[list[float]],
    ocr_reader: Any,
    fallback_plate_model: Any,
    source_video_id: str,
    source_hash: str | None = None,
    keep_boxes: list[list[float]] | None = None,
    precomputed_anpr: dict | None = None,
    best_plate_entry: dict | None = None,
    clip_executor: ThreadPoolExecutor | None = None,
) -> tuple[dict, float, bool]:
    raw_frame = best_entry["raw_frame"] if best_entry else fallback_frame
    veh_bbox = best_entry["bbox"] if best_entry else fallback_bbox

    if precomputed_anpr is not None:
        anpr_res = precomputed_anpr
    else:
        anpr_res = _run_best_anpr(
            best_entry=best_entry,
            best_plate_entry=best_plate_entry,
            fallback_frame=fallback_frame,
            fallback_bbox=fallback_bbox,
            fallback_frame_idx=fallback_frame_idx,
            plate_entry=plate_entry,
            ocr_reader=ocr_reader,
            fallback_plate_model=fallback_plate_model,
        )

    effective_blur_boxes = (
        best_entry["blur_boxes"]
        if (best_entry and best_entry.get("blur_boxes") is not None)
        else blur_boxes
    )
    effective_keep_boxes = (
        list(best_entry["keep_boxes"])
        if (best_entry and best_entry.get("keep_boxes"))
        else (list(keep_boxes) if keep_boxes else [veh_bbox])
    )
    if vehicle_type == "Motorcycle":
        for b in effective_blur_boxes:
            if _person_fits_motorcycle(veh_bbox, b):
                effective_keep_boxes.append(b)

    display_frame = raw_frame.copy()
    if privacy_blur and effective_blur_boxes:
        display_frame = apply_privacy_blur(
            display_frame, effective_keep_boxes, effective_blur_boxes
        )
    annotated = draw_annotations(
        display_frame,
        [
            {
                "vehicle_id": vehicle_id,
                "bbox": veh_bbox,
                "label": vehicle_type,
                "violation": violation_type,
                "conf": confidence_score,
            }
        ],
    )

    ts_now = utcnow_naive()
    ts_str = ts_now.strftime("%Y-%m-%d %H:%M:%S")
    pending_clip_event_id: str | None = None
    with EVENT_ID_LOCK, get_session(engine) as s:
        upsert_vehicle(
            s,
            vehicle_id=vehicle_id,
            vehicle_type=vehicle_type,
            registration_number=anpr_res["plate_text"],
            source_video_id=source_video_id,
            detected_at=ts_now,
        )
        existing_best, should_insert = resolve_duplicate_violation(
            s,
            source_hash=source_hash,
            vehicle_id=vehicle_id,
            violation_type=violation_type,
            confidence_score=confidence_score,
            ocr_confidence=anpr_res["ocr_confidence"],
            registration_number=anpr_res["plate_text"],
        )
        if not should_insert and existing_best is not None:
            event_summary = {
                "event_id": existing_best.event_id,
                "vehicle_id": existing_best.vehicle_id,
                "violation_type": existing_best.violation_type,
                "registration_number": existing_best.registration_number,
                "confidence_score": existing_best.confidence_score,
                "timestamp": existing_best.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "image_path": (
                    existing_best.evidence.image_path if existing_best.evidence else None
                ),
            }
            return event_summary, float(anpr_res["latency_ms"]), False

        event_id = next_event_id(s)
        defer_clip = clip_executor is not None and len(rolling_frames) >= 2
        artifacts = save_evidence_artifacts(
            event_id=event_id,
            raw_frame=raw_frame,
            annotated_frame=annotated,
            plate_crop=anpr_res["plate_crop_bgr"],
            timestamp_str=ts_str,
            camera_id=camera_id,
            vehicle_id=vehicle_id,
            violation_label=violation_type,
            rolling_frames=rolling_frames,
            fps=fps,
            clip_executor=clip_executor,
            defer_clip_submit=defer_clip,
        )
        v = create_violation_with_evidence(
            s,
            event_id=event_id,
            vehicle_id=vehicle_id,
            vehicle_type=vehicle_type,
            violation_type=violation_type,
            registration_number=anpr_res["plate_text"],
            ocr_confidence=anpr_res["ocr_confidence"],
            confidence_score=confidence_score,
            camera_id=camera_id,
            image_path=artifacts["image_path"],
            raw_image_path=artifacts["raw_image_path"],
            video_path=artifacts["video_path"],
            number_plate_crop=artifacts["number_plate_crop"],
            rider_count=rider_count,
            run_id=run_id,
            source_hash=source_hash,
            timestamp=ts_now,
        )
        if defer_clip:
            pending_clip_event_id = event_id
        event_summary = {
            "event_id": v.event_id,
            "vehicle_id": v.vehicle_id,
            "violation_type": v.violation_type,
            "registration_number": v.registration_number,
            "confidence_score": v.confidence_score,
            "timestamp": ts_str,
            "image_path": artifacts["image_path"],
        }

    if pending_clip_event_id is not None and clip_executor is not None:
        frames_copy = list(rolling_frames)

        def _encode_and_hash() -> None:
            clip_out = encode_evidence_clip_for_event(pending_clip_event_id, frames_copy, fps)
            clip_sha = _compute_file_sha256(clip_out)
            with get_session(engine) as s:
                ev_row = s.query(Evidence).filter(Evidence.event_id == pending_clip_event_id).one_or_none()
                if ev_row is not None:
                    ev_row.video_path = clip_out
                    ev_row.video_sha256 = clip_sha

        clip_executor.submit(_encode_and_hash)

    return event_summary, float(anpr_res["latency_ms"]), True
