"""Background video processor, single-image analyzer, synthetic video generator, and benchmark."""

import hashlib
import threading
import time
import uuid
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy import Engine

from app.config import (
    BENCHMARK_TEST_DIR,
    CAMERA_ID,
    CAMERA_LOCATION,
    CONFIDENCE_THRESHOLD,
    MAX_FRAME_EDGE,
    PLATE_RECOGNIZER_API_KEY,
    TARGET_ANALYSIS_FPS,
    TRACKER_CONFIG,
    VIDEOS_DIR,
)
from app.db.database import (
    EVENT_ID_LOCK,
    create_violation_with_evidence,
    get_default_engine,
    get_session,
    next_event_id,
    resolve_duplicate_violation,
    upsert_camera,
    upsert_vehicle,
)
from app.db.models import ProcessingRun, utcnow_naive
from app.vision.anpr import recognize_plate
from app.vision.associator import (
    _person_fits_motorcycle,
    associate_riders_to_motorcycles,
    box_center,
    box_iou,
    merge_roi_persons_for_triple_check,
    needs_triple_riding_recheck,
)
from app.vision.evidence import (
    apply_low_light_enhancement,
    apply_privacy_blur,
    draw_annotations,
    save_evidence_artifacts,
    transcode_to_h264,
)
from app.vision.models_loader import (
    INFERENCE_LOCK,
    classify_helmet_label,
    get_coco_image_model,
    get_coco_model,
    get_custom_traffic_model,
    get_helmet_verify_model,
    get_ocr_reader,
    get_plate_fallback_model,
    reset_coco_tracker,
)
from app.vision.violation_engine import (
    BestFrameSelector,
    SlidingWindowVoter,
    TrajectoryAnalyzer,
    fuse_helmet_evidence,
)

# COCO class IDs used in traffic surveillance
COCO_PERSON = 0
COCO_BICYCLE = 1
COCO_CAR = 2
COCO_MOTORCYCLE = 3
COCO_BUS = 5
COCO_TRUCK = 7
COCO_TRAFFIC_LIGHT = 9
VEHICLE_CLASS_MAP = {
    COCO_BICYCLE: "Bicycle",
    COCO_CAR: "Car",
    COCO_MOTORCYCLE: "Motorcycle",
    COCO_BUS: "Bus",
    COCO_TRUCK: "Truck",
}
VEHICLE_PREFIX_MAP = {
    "Motorcycle": "BIKE",
    "Car": "CAR",
    "Bus": "BUS",
    "Truck": "TRUCK",
    "Bicycle": "CYCLE",
}


def _resize_to_max_edge(frame_bgr: np.ndarray, max_edge: int = MAX_FRAME_EDGE) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return frame_bgr
    scale = max_edge / float(longest)
    return cv2.resize(
        frame_bgr,
        (max(2, int(round(w * scale)) // 2 * 2), max(2, int(round(h * scale)) // 2 * 2)),
    )


def _format_vehicle_id(vehicle_type: str, track_id: int) -> str:
    prefix = VEHICLE_PREFIX_MAP.get(vehicle_type, "VEH")
    return f"{prefix}_{track_id:03d}"


def _detect_red_traffic_light(frame_bgr: np.ndarray, tl_boxes: list[list[float]]) -> bool:
    """Estimate if any detected traffic light has an active red top lamp."""
    h, w = frame_bgr.shape[:2]
    for box in tl_boxes:
        x1, y1, x2, y2 = [max(0, int(round(v))) for v in box]
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 6 or y2 - y1 < 12:
            continue
        top_third = frame_bgr[y1 : y1 + max(4, (y2 - y1) // 3), x1:x2]
        hsv = cv2.cvtColor(top_third, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 90, 90]), np.array([12, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([165, 90, 90]), np.array([180, 255, 255]))
        red_ratio = float(np.count_nonzero(mask1 | mask2)) / float(
            top_third.shape[0] * top_third.shape[1]
        )
        if red_ratio >= 0.12:
            return True
    return False


def generate_synthetic_test_video(
    output_path: str | Path, num_frames: int = 30, fps: float = 10.0
) -> Path:
    """Create a lightweight synthetic traffic clip for smoke-testing when no camera video is uploaded."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 360
    raw_tmp = out.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(num_frames):
        frame = np.full((h, w, 3), 38, dtype=np.uint8)
        cv2.rectangle(frame, (0, 80), (w, 300), (64, 68, 76), -1)
        cv2.line(frame, (0, 210), (w, 210), (220, 220, 220), 2)
        x = 60 + i * 14
        cv2.rectangle(frame, (x, 150), (x + 70, 200), (40, 140, 230), -1)
        cv2.circle(frame, (x + 15, 202), 10, (20, 20, 20), -1)
        cv2.circle(frame, (x + 55, 202), 10, (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"SYNTHETIC CCTV FRAME {i + 1:03d}",
            (18, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (220, 230, 240),
            2,
        )
        writer.write(frame)
    writer.release()
    if transcode_to_h264(raw_tmp, out):
        raw_tmp.unlink(missing_ok=True)
    else:
        raw_tmp.replace(out)
    return out


def _extract_coco_detections(
    result, has_track_ids: bool = True
) -> tuple[list[dict], list[dict], list[list[float]]]:
    vehicles: list[dict] = []
    persons: list[dict] = []
    traffic_lights: list[list[float]] = []

    if result.boxes is None or len(result.boxes) == 0:
        return vehicles, persons, traffic_lights

    xyxy = result.boxes.xyxy.cpu().numpy()
    cls_ids = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    tids = (
        result.boxes.id.cpu().numpy().astype(int)
        if has_track_ids and result.boxes.id is not None
        else [-(idx + 1) for idx in range(len(xyxy))]
    )

    for box, cid, conf, tid in zip(xyxy, cls_ids, confs, tids):
        bbox = [float(v) for v in box]
        if cid == COCO_PERSON:
            persons.append({"bbox": bbox, "conf": float(conf), "track_id": int(tid)})
        elif cid == COCO_TRAFFIC_LIGHT:
            traffic_lights.append(bbox)
        elif cid in VEHICLE_CLASS_MAP:
            vehicles.append(
                {
                    "bbox": bbox,
                    "conf": float(conf),
                    "track_id": int(tid),
                    "vehicle_type": VEHICLE_CLASS_MAP[cid],
                }
            )
    return vehicles, persons, traffic_lights


def _recheck_triple_riding(
    coco_det_model: Any,
    frame: np.ndarray,
    assoc_item: dict,
    *,
    fit_fn: Any = None,
    excluded_boxes: Sequence[Sequence[float]] | None = None,
) -> list[dict]:
    """Run gated low-confidence person detection inside a 2-rider bike union ROI."""
    riders = assoc_item["riders"]
    if not needs_triple_riding_recheck(len(riders)):
        return riders
    rx1, ry1, rx2, ry2 = assoc_item["roi_bbox"]
    rcrop = frame[ry1:ry2, rx1:rx2]
    if rcrop.size == 0:
        return riders
    with INFERENCE_LOCK:
        low_res = coco_det_model(rcrop, classes=[COCO_PERSON], conf=0.22, verbose=False)[0]
    roi_p: list[dict] = []
    if low_res.boxes is not None and len(low_res.boxes) > 0:
        for b, cf in zip(low_res.boxes.xyxy.cpu().numpy(), low_res.boxes.conf.cpu().numpy()):
            roi_p.append({"bbox": [float(x) for x in b], "conf": float(cf)})
    bike_bbox = assoc_item["motorcycle"]["bbox"]
    merged = merge_roi_persons_for_triple_check(
        bike_bbox, riders, roi_p, (rx1, ry1), excluded_boxes=excluded_boxes
    )
    if fit_fn is None:
        return merged
    return riders + [r for r in merged[len(riders):] if fit_fn(bike_bbox, r["bbox"])]


def _person_in_container(
    container_bbox: Sequence[float], person_bbox: Sequence[float]
) -> bool:
    """Return True when person center lies inside container_bbox (+10% horiz pad) with IoU >= 0.05."""
    cx1, cy1, cx2, cy2 = container_bbox
    cw = max(1.0, cx2 - cx1)
    pcx, pcy = box_center(person_bbox)
    if not (cx1 - 0.10 * cw <= pcx <= cx2 + 0.10 * cw and cy1 <= pcy <= cy2):
        return False
    return box_iou(container_bbox, person_bbox) >= 0.05


def _match_persons_inside_box(
    container_bbox: Sequence[float],
    persons: list[dict],
) -> list[dict]:
    """Match COCO person detections falling inside a motorcyclist container box."""
    return [p for p in persons if _person_in_container(container_bbox, p["bbox"])]


def _run_batched_roi_models(
    crops: list[np.ndarray], custom_model: Any, verify_model: Any
) -> list[tuple[list, list, list]]:
    """Run train2 + sharathhhhh helmet verifier in one batched forward pass each."""
    if not crops:
        return []
    with INFERENCE_LOCK:
        custom_preds = custom_model(crops, conf=0.25, verbose=False)
        verify_preds = verify_model(crops, conf=0.25, verbose=False)
    outputs = []
    for c_res, v_res in zip(custom_preds, verify_preds):
        helmets: list[tuple[list[float], float]] = []
        plates: list[list[float]] = []
        if c_res.boxes is not None and len(c_res.boxes) > 0:
            for b, cid, cf in zip(
                c_res.boxes.xyxy.cpu().numpy(),
                c_res.boxes.cls.cpu().numpy().astype(int),
                c_res.boxes.conf.cpu().numpy(),
            ):
                cname = str(custom_model.names.get(cid, "")).lower()
                if "helmet" in cname:
                    helmets.append(([float(x) for x in b], float(cf)))
                elif "plate" in cname:
                    plates.append([float(x) for x in b])

        v_list: list[tuple[str, float, list[float]]] = []
        if v_res.boxes is not None and len(v_res.boxes) > 0:
            for b, cid, cf in zip(
                v_res.boxes.xyxy.cpu().numpy(),
                v_res.boxes.cls.cpu().numpy().astype(int),
                v_res.boxes.conf.cpu().numpy(),
            ):
                lbl = classify_helmet_label(str(verify_model.names.get(cid, "")))
                v_list.append((lbl, float(cf), [float(x) for x in b]))

        outputs.append((helmets, plates, v_list))
    return outputs


def _rider_head_box(
    rider_bbox: list[float], roi_offset: tuple[int, int]
) -> list[float]:
    """Return the upper-half head/helmet zone of a rider box in ROI-crop coordinates."""
    ox, oy = roi_offset
    rx1, ry1, rx2, ry2 = rider_bbox
    rh = max(1.0, ry2 - ry1)
    return [rx1 - ox, ry1 - oy, rx2 - ox, ry1 + 0.55 * rh - oy]


def _evaluate_riders_helmet(
    riders: list[dict],
    helmets: list[tuple[list[float], float]],
    v_list: list[tuple[str, float, list[float]]],
    roi_offset: tuple[int, int],
) -> tuple[str, float]:
    """Evaluate helmet compliance per rider so a helmeted driver never hides an unhelmeted pillion."""
    if not riders:
        verdict = fuse_helmet_evidence(helmets, v_list)
        confs = [c for lbl, c, _ in v_list if lbl == "no_helmet"]
        return verdict, (max(confs) if confs else 0.0)

    saw_helmet = False
    no_helmet_confs: list[float] = []
    head_boxes: list[list[float]] = []
    for rider in riders:
        hbox = _rider_head_box(rider["bbox"], roi_offset)
        head_boxes.append(hbox)
        r_verdict = fuse_helmet_evidence(helmets, v_list, head_box=hbox)
        if r_verdict == "no_helmet":
            local_confs = [
                c
                for lbl, c, v_box in v_list
                if lbl == "no_helmet" and box_iou(v_box, hbox) >= 0.05
            ]
            no_helmet_confs.extend(
                local_confs or [c for lbl, c, _ in v_list if lbl == "no_helmet"]
            )
        elif r_verdict == "helmet":
            saw_helmet = True

    # Catch unhelmeted pillions inside the bike ROI even if COCO missed their person box
    for lbl, c, v_box in v_list:
        if lbl != "no_helmet" or any(box_iou(v_box, hb) >= 0.05 for hb in head_boxes):
            continue
        if fuse_helmet_evidence(helmets, v_list, head_box=v_box) == "no_helmet":
            no_helmet_confs.append(c)

    if no_helmet_confs:
        return "no_helmet", max(no_helmet_confs)
    if saw_helmet:
        return "helmet", 0.0
    return "uncertain", 0.0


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
) -> tuple[dict, float]:
    raw_frame = best_entry["raw_frame"] if best_entry else fallback_frame
    veh_bbox = best_entry["bbox"] if best_entry else fallback_bbox
    target_frame_idx = best_entry["frame_idx"] if best_entry else fallback_frame_idx

    if precomputed_anpr is not None:
        anpr_res = precomputed_anpr
    else:
        veh_crop = best_entry["crop_bgr"] if best_entry else None
        if veh_crop is None or veh_crop.size == 0:
            x1, y1, x2, y2 = [max(0, int(round(v))) for v in veh_bbox]
            veh_crop = raw_frame[y1:y2, x1:x2]

        best_plates = best_entry.get("plate_boxes") if best_entry else None
        effective_plate_entry = (
            (target_frame_idx, best_plates) if best_plates else plate_entry
        )
        local_plates = _map_frame_plates_to_veh_crop(
            effective_plate_entry, target_frame_idx, veh_bbox
        )
        with INFERENCE_LOCK:
            anpr_res = recognize_plate(
                veh_crop,
                plate_boxes=local_plates,
                ocr_reader=ocr_reader,
                fallback_plate_model=fallback_plate_model,
                api_key=PLATE_RECOGNIZER_API_KEY,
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
    with EVENT_ID_LOCK:
        with get_session(engine) as s:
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
                return event_summary, float(anpr_res["latency_ms"])

            event_id = next_event_id(s)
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
            event_summary = {
                "event_id": v.event_id,
                "vehicle_id": v.vehicle_id,
                "violation_type": v.violation_type,
                "registration_number": v.registration_number,
                "confidence_score": v.confidence_score,
                "timestamp": ts_str,
                "image_path": artifacts["image_path"],
            }
    return event_summary, float(anpr_res["latency_ms"])


def extract_video_calibration_frame(
    video_path: str | Path,
    *,
    low_light: bool = False,
) -> tuple[np.ndarray | None, dict]:
    """Read Frame 1 resized to MAX_FRAME_EDGE so UI calibration aligns pixel-for-pixel with process_video."""
    src = Path(video_path)
    if not src.is_file():
        return None, {}
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None, {}
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if native_fps <= 1.0 or native_fps > 120.0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, raw_bgr = cap.read()
        if not ok or raw_bgr is None:
            return None, {}
        frame = _resize_to_max_edge(raw_bgr, MAX_FRAME_EDGE)
        if low_light:
            frame = apply_low_light_enhancement(frame)
        fh, fw = frame.shape[:2]
        return frame, {
            "width": fw,
            "height": fh,
            "native_fps": native_fps,
            "total_frames": total_frames,
        }
    finally:
        cap.release()


def process_video(
    *,
    video_path: str | Path,
    camera_id: str = CAMERA_ID,
    camera_location: str = CAMERA_LOCATION,
    target_analysis_fps: float = TARGET_ANALYSIS_FPS,
    every_frame: bool = False,
    conf_threshold: float = CONFIDENCE_THRESHOLD,
    low_light: bool = False,
    privacy_blur: bool = True,
    stop_line_y: int | None = None,
    permitted_direction: str | None = None,
    red_light_active: bool = True,
    engine: Engine | None = None,
    cancel_event: threading.Event | None = None,
    preview_callback: Any = None,
    event_callback: Any = None,
    run_id: int | None = None,
) -> dict:
    """Process a traffic video end-to-end with ByteTrack, ROI fusion, voting, ANPR, and H.264 output."""
    db_engine = engine or get_default_engine()
    src = Path(video_path)
    cap: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    coco_model: Any = None

    try:
        if not every_frame and target_analysis_fps <= 0:
            raise ValueError("target_analysis_fps must be > 0")
        if not src.is_file():
            raise FileNotFoundError(f"Video not found: {src}")

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {src}")

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if native_fps <= 1.0 or native_fps > 120.0:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = 1 if every_frame else max(1, round(native_fps / float(target_analysis_fps)))

        with get_session(db_engine) as s:
            upsert_camera(s, camera_id, camera_id, camera_location, src.name)
            if run_id is None:
                run_row = ProcessingRun(
                    video_name=src.name,
                    camera_id=camera_id,
                    status="running",
                    total_frames=total_frames,
                )
                s.add(run_row)
                s.flush()
                run_id = run_row.id

        coco_model = get_coco_model()
        coco_det_model = get_coco_image_model()
        custom_model = get_custom_traffic_model()
        verify_model = get_helmet_verify_model()
        plate_fallback = get_plate_fallback_model()
        ocr_reader = get_ocr_reader()
        reset_coco_tracker(coco_model)

        effective_fps = native_fps / float(stride)
        win_size = max(5, round(effective_fps * 0.5))
        min_votes = max(3, round(effective_fps * 0.3))
        voter = SlidingWindowVoter(window_size=win_size, min_votes=min_votes)
        best_selector = BestFrameSelector()
        traj_analyzer = TrajectoryAnalyzer(
            stop_line_y=stop_line_y,
            permitted_direction=permitted_direction,
            red_light_active=red_light_active,
        )

        rolling_buffer: deque[np.ndarray] = deque(maxlen=max(10, int(native_fps * 3)))
        prev_centers: dict[int, tuple[float, float]] = {}
        seen_vehicles: dict[int, str] = {}
        confirmed_violations: dict[int, str] = {}
        plate_cache_boxes: dict[int, tuple[int, list[list[float]]]] = {}
        ocr_latencies: list[float] = []
        plates_recognized = 0
        total_violations = 0

        raw_out_mp4 = VIDEOS_DIR / f"annotated_run_{run_id}.tmp.mp4"
        final_out_mp4 = VIDEOS_DIR / f"annotated_run_{run_id}.mp4"
        VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        last_tracks_overlay: list[dict] = []
        last_blur_boxes: list[list[float]] = []
        last_keep_boxes: list[list[float]] = []

        t_start = time.perf_counter()
        processed_frames = 0
        status = "completed"
        source_video_id = f"run_{run_id}_{src.stem}"
        source_hash = _compute_file_hash(src)

        def _record_violation(
            *,
            tid: int,
            vid: str,
            vtype: str,
            vlabel: str,
            vconf: float,
            rider_cnt: int | None,
            cur_frame: np.ndarray,
            cur_bbox: list[float],
            cur_fidx: int,
            blur_boxes: list[list[float]],
            keep_boxes: list[list[float]] | None = None,
        ) -> None:
            nonlocal plates_recognized, total_violations
            confirmed_violations[tid] = vlabel
            ev_sum, lat = _persist_violation(
                engine=db_engine,
                run_id=run_id,
                camera_id=camera_id,
                vehicle_id=vid,
                vehicle_type=vtype,
                violation_type=vlabel,
                confidence_score=vconf,
                rider_count=rider_cnt,
                best_entry=best_selector.get_best(tid),
                fallback_frame=cur_frame,
                fallback_bbox=cur_bbox,
                fallback_frame_idx=cur_fidx,
                plate_entry=plate_cache_boxes.get(tid),
                rolling_frames=list(rolling_buffer),
                fps=native_fps,
                privacy_blur=privacy_blur,
                blur_boxes=blur_boxes,
                ocr_reader=ocr_reader,
                fallback_plate_model=plate_fallback,
                source_video_id=source_video_id,
                source_hash=source_hash,
                keep_boxes=keep_boxes,
            )
            ocr_latencies.append(lat)
            if ev_sum["registration_number"] != "Not Recognized":
                plates_recognized += 1
            total_violations += 1
            if event_callback:
                event_callback(ev_sum)

        frame_idx = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                status = "cancelled"
                break
            ok, raw_bgr = cap.read()
            if not ok:
                break

            frame = _resize_to_max_edge(raw_bgr, MAX_FRAME_EDGE)
            if low_light:
                frame = apply_low_light_enhancement(frame)

            if writer is None:
                fh, fw = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(raw_out_mp4),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    native_fps,
                    (fw, fh),
                )

            rolling_buffer.append(frame.copy())

            if frame_idx % stride == 0:
                with INFERENCE_LOCK:
                    track_res = coco_model.track(
                        frame,
                        persist=True,
                        tracker=str(TRACKER_CONFIG),
                        classes=[0, 1, 2, 3, 5, 7, 9],
                        conf=conf_threshold,
                        iou=0.50,
                        verbose=False,
                    )[0]
                vehicles, persons, traffic_lights = _extract_coco_detections(track_res, True)
                last_blur_boxes = [p["bbox"] for p in persons]

                velocities: dict[int, tuple[float, float]] = {}
                for obj in vehicles + persons:
                    tid = obj["track_id"]
                    cx, cy = box_center(obj["bbox"])
                    if tid in prev_centers:
                        px, py = prev_centers[tid]
                        velocities[tid] = (cx - px, cy - py)
                    prev_centers[tid] = (cx, cy)

                red_active = (
                    _detect_red_traffic_light(frame, traffic_lights)
                    if traffic_lights
                    else red_light_active
                )

                motorcycles = []
                for veh in vehicles:
                    tid = veh["track_id"]
                    vtype = veh["vehicle_type"]
                    vid = _format_vehicle_id(vtype, tid)
                    seen_vehicles[tid] = vtype
                    vx1, vy1, vx2, vy2 = [max(0, int(round(x))) for x in veh["bbox"]]
                    vcrop = frame[vy1:vy2, vx1:vx2]
                    if vcrop.size > 0:
                        best_selector.consider(
                            tid,
                            vcrop,
                            veh["bbox"],
                            raw_frame=frame,
                            frame_idx=frame_idx,
                            blur_boxes=last_blur_boxes,
                            keep_boxes=[veh["bbox"]],
                        )

                    for traj_viol in traj_analyzer.update(
                        tid, veh["bbox"], frame_idx, red_light_active=red_active
                    ):
                        _record_violation(
                            tid=tid,
                            vid=vid,
                            vtype=vtype,
                            vlabel=traj_viol,
                            vconf=veh["conf"],
                            rider_cnt=None,
                            cur_frame=frame,
                            cur_bbox=veh["bbox"],
                            cur_fidx=frame_idx,
                            blur_boxes=last_blur_boxes,
                        )

                    if vtype == "Motorcycle":
                        motorcycles.append(veh)

                assoc_list = associate_riders_to_motorcycles(
                    motorcycles, persons, frame.shape, track_velocities=velocities
                )

                batch_items: list[dict] = []
                batch_crops: list[np.ndarray] = []
                riders_by_tid: dict[int, list[dict]] = {}
                for idx, item in enumerate(assoc_list):
                    bike = item["motorcycle"]
                    tid = bike["track_id"]
                    other_riders = [
                        r["bbox"]
                        for j, other in enumerate(assoc_list)
                        if j != idx
                        for r in other["riders"]
                    ]
                    riders = _recheck_triple_riding(
                        coco_det_model, frame, item, excluded_boxes=other_riders
                    )
                    riders_by_tid[tid] = riders
                    rider_cnt = len(riders)
                    bike_keep = [bike["bbox"]] + [r["bbox"] for r in riders]
                    best_selector.update_keep_boxes(tid, frame_idx, bike_keep)

                    if voter.update(tid, "Triple Riding", rider_cnt >= 3):
                        _record_violation(
                            tid=tid,
                            vid=_format_vehicle_id("Motorcycle", tid),
                            vtype="Motorcycle",
                            vlabel="Triple Riding",
                            vconf=bike["conf"],
                            rider_cnt=rider_cnt,
                            cur_frame=frame,
                            cur_bbox=bike["bbox"],
                            cur_fidx=frame_idx,
                            blur_boxes=last_blur_boxes,
                            keep_boxes=bike_keep,
                        )

                    if rider_cnt >= 1 and not voter.is_confirmed(tid, "No Helmet"):
                        rx1, ry1, rx2, ry2 = item["roi_bbox"]
                        rcrop = frame[ry1:ry2, rx1:rx2]
                        if rcrop.size > 0:
                            batch_items.append({**item, "riders": riders})
                            batch_crops.append(rcrop)

                batch_outputs = _run_batched_roi_models(batch_crops, custom_model, verify_model)
                for item, (helmets, plates, v_list) in zip(batch_items, batch_outputs):
                    tid = item["motorcycle"]["track_id"]
                    rx1, ry1, _, _ = item["roi_bbox"]
                    if plates:
                        frame_plates = [
                            [p[0] + rx1, p[1] + ry1, p[2] + rx1, p[3] + ry1] for p in plates
                        ]
                        plate_cache_boxes[tid] = (frame_idx, frame_plates)
                        best_selector.attach_plate_boxes(tid, frame_idx, frame_plates)

                    verdict, v_conf = _evaluate_riders_helmet(
                        item["riders"], helmets, v_list, (rx1, ry1)
                    )
                    if verdict in ("helmet", "no_helmet"):
                        if voter.update(tid, "No Helmet", verdict == "no_helmet"):
                            bike_keep = [item["motorcycle"]["bbox"]] + [
                                r["bbox"] for r in item["riders"]
                            ]
                            _record_violation(
                                tid=tid,
                                vid=_format_vehicle_id("Motorcycle", tid),
                                vtype="Motorcycle",
                                vlabel="No Helmet",
                                vconf=v_conf or item["motorcycle"]["conf"],
                                rider_cnt=len(item["riders"]),
                                cur_frame=frame,
                                cur_bbox=item["motorcycle"]["bbox"],
                                cur_fidx=frame_idx,
                                blur_boxes=last_blur_boxes,
                                keep_boxes=bike_keep,
                            )

                last_tracks_overlay = [
                    {
                        "track_id": v["track_id"],
                        "vehicle_id": _format_vehicle_id(v["vehicle_type"], v["track_id"]),
                        "bbox": v["bbox"],
                        "label": v["vehicle_type"],
                        "conf": v["conf"],
                        "violation": confirmed_violations.get(v["track_id"]),
                    }
                    for v in vehicles
                ]
                last_keep_boxes = []
                for t in last_tracks_overlay:
                    if t.get("violation") is not None:
                        last_keep_boxes.append(t["bbox"])
                        last_keep_boxes.extend(
                            r["bbox"] for r in riders_by_tid.get(t["track_id"], ())
                        )

                if frame_idx % (stride * 30) == 0:
                    best_selector.prune_stale(frame_idx, max_age_frames=max(150, stride * 30))

            rendered = frame
            if privacy_blur and last_blur_boxes:
                rendered = apply_privacy_blur(rendered, last_keep_boxes, last_blur_boxes)
            rendered = draw_annotations(
                rendered,
                last_tracks_overlay,
                stop_line_y=stop_line_y,
                permitted_direction=permitted_direction,
            )

            writer.write(rendered)
            if preview_callback and frame_idx % stride == 0:
                preview_callback(rendered)

            processed_frames += 1
            frame_idx += 1

            if processed_frames % 15 == 0:
                elapsed = max(0.01, time.perf_counter() - t_start)
                with get_session(db_engine) as s:
                    run_row = s.get(ProcessingRun, run_id)
                    if run_row:
                        run_row.processed_frames = processed_frames
                        run_row.progress = (
                            min(0.95, processed_frames / total_frames) if total_frames > 0 else 0.0
                        )
                        run_row.processing_fps = round(processed_frames / elapsed, 2)
                        run_row.total_vehicles = len(seen_vehicles)
                        run_row.total_motorcycles = sum(
                            1 for t in seen_vehicles.values() if t == "Motorcycle"
                        )
                        run_row.total_violations = total_violations
    except Exception as exc:
        err_msg = str(exc)
        if run_id is not None:
            with get_session(db_engine) as s:
                run_row = s.get(ProcessingRun, run_id)
                if run_row:
                    run_row.status = "failed"
                    run_row.error_message = err_msg
                    run_row.finished_at = utcnow_naive()
        raise
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if coco_model is not None:
            reset_coco_tracker(coco_model)

    out_video_str: str | None = None
    if raw_out_mp4.is_file():
        if transcode_to_h264(raw_out_mp4, final_out_mp4):
            raw_out_mp4.unlink(missing_ok=True)
            out_video_str = str(final_out_mp4)
        else:
            out_video_str = str(raw_out_mp4)

    duration = max(0.01, time.perf_counter() - t_start)
    proc_fps = round(processed_frames / duration, 2)
    avg_ocr = round(sum(ocr_latencies) / len(ocr_latencies), 2) if ocr_latencies else 0.0
    total_motos = sum(1 for t in seen_vehicles.values() if t == "Motorcycle")

    with get_session(db_engine) as s:
        for tid, vtype in seen_vehicles.items():
            upsert_vehicle(
                s,
                vehicle_id=_format_vehicle_id(vtype, tid),
                vehicle_type=vtype,
                source_video_id=source_video_id,
            )
        run_row = s.get(ProcessingRun, run_id)
        if run_row:
            run_row.status = status
            run_row.progress = 1.0 if status == "completed" else run_row.progress
            run_row.processed_frames = processed_frames
            run_row.processing_fps = proc_fps
            run_row.duration_sec = round(duration, 2)
            run_row.total_vehicles = len(seen_vehicles)
            run_row.total_motorcycles = total_motos
            run_row.total_violations = total_violations
            run_row.plates_recognized = plates_recognized
            run_row.avg_ocr_latency_ms = avg_ocr
            run_row.output_video_path = out_video_str
            run_row.finished_at = utcnow_naive()

    return {
        "run_id": run_id,
        "status": status,
        "processed_frames": processed_frames,
        "processing_fps": proc_fps,
        "duration_sec": round(duration, 2),
        "total_vehicles": len(seen_vehicles),
        "total_motorcycles": total_motos,
        "total_violations": total_violations,
        "plates_recognized": plates_recognized,
        "avg_ocr_latency_ms": avg_ocr,
        "output_video_path": out_video_str,
    }


def _encode_crop_jpeg(crop_bgr: np.ndarray | None) -> bytes | None:
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    ok_enc, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok_enc else None


def _finalize_image_motorcycle(
    *,
    frame: np.ndarray,
    src_stem: str,
    source_hash: str | None = None,
    db_engine: Engine,
    camera_id: str,
    track_id: int,
    vehicle_id: str,
    bbox: list[float],
    det_conf: float,
    overlay_label: str,
    summary_type: str,
    rider_count: int,
    viol_label: str | None,
    helmet_status: str,
    frame_plates: list[list[float]],
    bike_keep_boxes: list[list[float]],
    blur_boxes: list[list[float]],
    privacy_blur: bool,
    save_to_db: bool,
    ocr_reader: Any,
    plate_fallback: Any,
    overlay_tracks: list[dict],
    detections_summary: list[dict],
    plate_previews: list[dict],
    matched_plate_boxes: list[list[float]],
    keep_boxes: list[list[float]],
    events: list[dict],
) -> None:
    """Run ANPR once for a single-image motorcycle/motorcyclist and emit overlays, previews, and violations."""
    fh, fw = frame.shape[:2]
    bx1, by1, bx2, by2 = [max(0, int(round(x))) for x in bbox]
    bx2, by2 = min(fw, bx2), min(fh, by2)
    veh_crop = frame[by1:by2, bx1:bx2]

    matched_plate_boxes.extend(frame_plates)
    local_plates = _map_frame_plates_to_veh_crop((0, frame_plates), 0, bbox)
    with INFERENCE_LOCK:
        anpr_res = recognize_plate(
            veh_crop,
            plate_boxes=local_plates,
            ocr_reader=ocr_reader,
            fallback_plate_model=plate_fallback,
            api_key=PLATE_RECOGNIZER_API_KEY,
        )

    overlay_tracks.append(
        {
            "track_id": track_id,
            "vehicle_id": vehicle_id,
            "bbox": bbox,
            "label": overlay_label,
            "conf": det_conf,
            "violation": viol_label,
        }
    )
    detections_summary.append(
        {
            "Vehicle ID": vehicle_id,
            "Type": summary_type,
            "Riders": rider_count,
            "Status": helmet_status,
            "Plate": anpr_res["plate_text"],
            "OCR Conf": f"{anpr_res['ocr_confidence']:.0%}",
            "Det Conf": f"{det_conf:.0%}",
        }
    )
    if anpr_res["plate_crop_bgr"] is not None:
        plate_previews.append(
            {
                "label": vehicle_id,
                "plate_text": anpr_res["plate_text"],
                "ocr_confidence": anpr_res["ocr_confidence"],
                "crop_jpeg_bytes": _encode_crop_jpeg(anpr_res["plate_crop_bgr"]),
            }
        )

    if not viol_label:
        return

    keep_boxes.extend(bike_keep_boxes)
    if save_to_db:
        ev_sum, _ = _persist_violation(
            engine=db_engine,
            run_id=None,
            camera_id=camera_id,
            vehicle_id=vehicle_id,
            vehicle_type="Motorcycle",
            violation_type=viol_label,
            confidence_score=det_conf,
            rider_count=rider_count,
            best_entry=None,
            fallback_frame=frame,
            fallback_bbox=bbox,
            fallback_frame_idx=0,
            plate_entry=(0, frame_plates) if frame_plates else None,
            rolling_frames=[],
            fps=10.0,
            privacy_blur=privacy_blur,
            blur_boxes=blur_boxes,
            ocr_reader=ocr_reader,
            fallback_plate_model=plate_fallback,
            source_video_id=f"img_{src_stem}",
            source_hash=source_hash,
            keep_boxes=bike_keep_boxes,
            precomputed_anpr=anpr_res,
        )
        events.append(ev_sum)
    else:
        events.append(
            {
                "event_id": "PREVIEW",
                "vehicle_id": vehicle_id,
                "violation_type": viol_label,
                "registration_number": anpr_res["plate_text"],
                "confidence_score": round(det_conf, 3),
                "timestamp": "Preview (Unsaved)",
                "image_path": None,
            }
        )


def _verdict_to_status(verdict: str) -> tuple[str | None, str]:
    if verdict == "no_helmet":
        return "No Helmet", "No Helmet"
    if verdict == "uncertain":
        return None, "Uncertain"
    return None, "Safe (Helmet)"


def _evaluate_unassociated_helmet(
    local_helmets: list[tuple[list[float], float]],
    v_list: list[tuple[str, float, list[float]]],
) -> str:
    """Evaluate helmet compliance per verify_model head box when COCO missed rider boxes."""
    if not v_list:
        return fuse_helmet_evidence(local_helmets, v_list)
    sub_verdicts = [
        fuse_helmet_evidence(local_helmets, v_list, head_box=v_box)
        for _, _, v_box in v_list
    ]
    if "no_helmet" in sub_verdicts:
        return "no_helmet"
    if "helmet" in sub_verdicts or fuse_helmet_evidence(local_helmets, v_list) == "helmet":
        return "helmet"
    return "uncertain"


def process_single_image(
    image_path: str | Path,
    *,
    camera_id: str = CAMERA_ID,
    camera_location: str = CAMERA_LOCATION,
    conf_threshold: float = CONFIDENCE_THRESHOLD,
    low_light: bool = False,
    privacy_blur: bool = True,
    save_to_db: bool = True,
    engine: Engine | None = None,
) -> dict:
    """Analyze a single photo with hybrid COCO + custom helmet/plate models and optional DB persistence."""
    src = Path(image_path)
    img = cv2.imread(str(src))
    if img is None:
        raise ValueError(f"Could not read image: {src}")
    source_hash = _compute_file_hash(src)

    frame = _resize_to_max_edge(img, MAX_FRAME_EDGE)
    if low_light:
        frame = apply_low_light_enhancement(frame)

    db_engine = engine or get_default_engine()
    if save_to_db:
        with get_session(db_engine) as s:
            upsert_camera(s, camera_id, camera_id, camera_location, src.name)

    coco_det_model = get_coco_image_model()
    custom_model = get_custom_traffic_model()
    verify_model = get_helmet_verify_model()
    plate_fallback = get_plate_fallback_model()
    ocr_reader = get_ocr_reader()

    with INFERENCE_LOCK:
        det = coco_det_model(
            frame, classes=[0, 1, 2, 3, 5, 7], conf=conf_threshold, iou=0.50, verbose=False
        )[0]
        full_custom = custom_model(
            frame, conf=max(0.25, conf_threshold * 0.8), iou=0.50, verbose=False
        )[0]

    vehicles, persons, _ = _extract_coco_detections(det, has_track_ids=False)
    motorcycles = [v for v in vehicles if v["vehicle_type"] == "Motorcycle"]
    assoc_list = associate_riders_to_motorcycles(motorcycles, persons, frame.shape)

    class_counts: dict[str, int] = {
        "motorcycle": len(motorcycles),
        "person": len(persons),
        "helmet": 0,
        "license_plate": 0,
        "motorcyclist": 0,
    }
    for v in vehicles:
        if v["vehicle_type"] != "Motorcycle":
            key = v["vehicle_type"].lower()
            class_counts[key] = class_counts.get(key, 0) + 1

    extra_boxes: list[dict] = []
    full_plate_boxes: list[list[float]] = []
    full_helmet_boxes: list[tuple[list[float], float]] = []
    raw_motorcyclists: list[tuple[list[float], float]] = []
    matched_rider_boxes = [r["bbox"] for it in assoc_list for r in it["riders"]]
    if full_custom.boxes is not None and len(full_custom.boxes) > 0:
        for b, cid, cf in zip(
            full_custom.boxes.xyxy.cpu().numpy(),
            full_custom.boxes.cls.cpu().numpy().astype(int),
            full_custom.boxes.conf.cpu().numpy(),
        ):
            cname = str(custom_model.names.get(cid, "")).lower()
            bbox = [float(x) for x in b]
            if cname in ("helmet", "license_plate", "motorcyclist"):
                class_counts[cname] = class_counts.get(cname, 0) + 1
            if cname in ("helmet", "license_plate"):
                extra_boxes.append({"bbox": bbox, "label": cname, "conf": float(cf), "kind": cname})
                if cname == "license_plate":
                    full_plate_boxes.append(bbox)
                else:
                    full_helmet_boxes.append((bbox, float(cf)))
            elif cname == "motorcyclist":
                already_covered = any(
                    box_iou(bbox, m["bbox"]) >= 0.15 for m in motorcycles
                ) or any(box_iou(bbox, rb) >= 0.30 for rb in matched_rider_boxes)
                if not already_covered:
                    raw_motorcyclists.append((bbox, float(cf)))

    # NMS-style deduplication among unmatched train2 motorcyclist detections
    unmatched_motorcyclists: list[tuple[list[float], float]] = []
    for bbox, cf in sorted(raw_motorcyclists, key=lambda x: x[1], reverse=True):
        if not any(box_iou(bbox, kept_b) >= 0.50 for kept_b, _ in unmatched_motorcyclists):
            unmatched_motorcyclists.append((bbox, cf))

    for idx, v in enumerate(vehicles):
        if v["vehicle_type"] != "Motorcycle" and not any(
            box_iou(v["bbox"], mb) >= 0.35 for mb, _ in unmatched_motorcyclists
        ):
            extra_boxes.append(
                {
                    "bbox": v["bbox"],
                    "label": _format_vehicle_id(v["vehicle_type"], idx + 1),
                    "conf": v["conf"],
                    "kind": "vehicle",
                }
            )

    crops = []
    crop_items = []
    for idx, item in enumerate(assoc_list):
        rx1, ry1, rx2, ry2 = item["roi_bbox"]
        rcrop = frame[ry1:ry2, rx1:rx2]
        if rcrop.size > 0:
            crops.append(rcrop)
            crop_items.append((idx + 1, item))

    batch_out = _run_batched_roi_models(crops, custom_model, verify_model)
    events: list[dict] = []
    overlay_tracks: list[dict] = []
    detections_summary: list[dict] = []
    plate_previews: list[dict] = []
    matched_plate_boxes: list[list[float]] = []
    blur_boxes = [p["bbox"] for p in persons]
    keep_boxes: list[list[float]] = []

    for (idx, item), (helmets, plates, v_list) in zip(crop_items, batch_out):
        bike = item["motorcycle"]
        vid = _format_vehicle_id("Motorcycle", idx)
        other_riders = [
            r["bbox"]
            for other in assoc_list
            if other["motorcycle"] is not bike
            for r in other["riders"]
        ]
        riders = _recheck_triple_riding(
            coco_det_model, frame, item, excluded_boxes=other_riders
        )
        rx1, ry1, _, _ = item["roi_bbox"]

        viol_label: str | None = None
        helmet_status = "Uncertain"
        if len(riders) >= 3:
            viol_label = "Triple Riding"
            helmet_status = "Triple Riding"
        elif riders:
            verdict, _ = _evaluate_riders_helmet(riders, helmets, v_list, (rx1, ry1))
            viol_label, helmet_status = _verdict_to_status(verdict)
        else:
            extra_helmets = list(helmets)
            for hb, hc in full_helmet_boxes:
                if box_iou(hb, bike["bbox"]) >= 0.02 or any(
                    box_iou(hb, mb) >= 0.05 and box_iou(mb, bike["bbox"]) >= 0.15
                    for mb, _ in raw_motorcyclists
                ):
                    extra_helmets.append(
                        ([hb[0] - rx1, hb[1] - ry1, hb[2] - rx1, hb[3] - ry1], hc)
                    )
            verdict = _evaluate_unassociated_helmet(extra_helmets, v_list)
            viol_label, helmet_status = _verdict_to_status(verdict)

        frame_plates = [[p[0] + rx1, p[1] + ry1, p[2] + rx1, p[3] + ry1] for p in plates]
        for fp in full_plate_boxes:
            if box_iou(fp, bike["bbox"]) >= 0.05:
                frame_plates.append(fp)

        _finalize_image_motorcycle(
            frame=frame,
            src_stem=src.stem,
            source_hash=source_hash,
            db_engine=db_engine,
            camera_id=camera_id,
            track_id=idx,
            vehicle_id=vid,
            bbox=bike["bbox"],
            det_conf=bike["conf"],
            overlay_label="Motorcycle",
            summary_type="Motorcycle",
            rider_count=len(riders),
            viol_label=viol_label,
            helmet_status=helmet_status,
            frame_plates=frame_plates,
            bike_keep_boxes=[bike["bbox"]] + [r["bbox"] for r in riders],
            blur_boxes=blur_boxes,
            privacy_blur=privacy_blur,
            save_to_db=save_to_db,
            ocr_reader=ocr_reader,
            plate_fallback=plate_fallback,
            overlay_tracks=overlay_tracks,
            detections_summary=detections_summary,
            plate_previews=plate_previews,
            matched_plate_boxes=matched_plate_boxes,
            keep_boxes=keep_boxes,
            events=events,
        )

    # Fallback for close-up/scooter motorcyclists detected by train2 when COCO missed Motorcycle
    fh, fw = frame.shape[:2]
    next_bike_idx = len(crop_items) + 1
    for m_idx, (mbox, mconf) in enumerate(unmatched_motorcyclists, start=next_bike_idx):
        mx1, my1, mx2, my2 = [max(0, int(round(x))) for x in mbox]
        mx2, my2 = min(fw, mx2), min(fh, my2)
        if mx2 <= mx1 or my2 <= my1:
            continue
        # Pad top by 8% so rider heads touching the upper border of train2 motorcyclist box aren't clipped
        my1_pad = max(0, my1 - int(0.08 * (my2 - my1)))
        mcrop = frame[my1_pad:my2, mx1:mx2]
        if mcrop.size == 0:
            continue
        vid = _format_vehicle_id("Motorcycle", m_idx)
        local_helmets = [
            ([hb[0] - mx1, hb[1] - my1_pad, hb[2] - mx1, hb[3] - my1_pad], hc)
            for hb, hc in full_helmet_boxes
            if box_iou(hb, mbox) >= 0.05
        ]
        with INFERENCE_LOCK:
            v_res = verify_model(mcrop, conf=0.25, verbose=False)[0]
        v_list = []
        if v_res.boxes is not None and len(v_res.boxes) > 0:
            for b, cid, cf in zip(
                v_res.boxes.xyxy.cpu().numpy(),
                v_res.boxes.cls.cpu().numpy().astype(int),
                v_res.boxes.conf.cpu().numpy(),
            ):
                v_list.append(
                    (classify_helmet_label(str(verify_model.names.get(cid, ""))), float(cf), [float(x) for x in b])
                )

        riders = _match_persons_inside_box(mbox, persons)
        if needs_triple_riding_recheck(len(riders)):
            riders = _recheck_triple_riding(
                coco_det_model,
                frame,
                {
                    "motorcycle": {"bbox": mbox},
                    "riders": riders,
                    "roi_bbox": [mx1, my1_pad, mx2, my2],
                },
                fit_fn=_person_in_container,
            )

        if len(riders) >= 3:
            viol_label, helmet_status = "Triple Riding", "Triple Riding"
        elif riders:
            verdict, _ = _evaluate_riders_helmet(riders, local_helmets, v_list, (mx1, my1_pad))
            viol_label, helmet_status = _verdict_to_status(verdict)
        else:
            verdict = _evaluate_unassociated_helmet(local_helmets, v_list)
            viol_label, helmet_status = _verdict_to_status(verdict)

        m_plates = [fp for fp in full_plate_boxes if box_iou(fp, mbox) >= 0.05]
        _finalize_image_motorcycle(
            frame=frame,
            src_stem=src.stem,
            source_hash=source_hash,
            db_engine=db_engine,
            camera_id=camera_id,
            track_id=m_idx,
            vehicle_id=vid,
            bbox=mbox,
            det_conf=mconf,
            overlay_label="Motorcyclist",
            summary_type="Motorcyclist",
            rider_count=max(1, len(riders)),
            viol_label=viol_label,
            helmet_status=helmet_status,
            frame_plates=m_plates,
            bike_keep_boxes=[mbox] + [r["bbox"] for r in riders],
            blur_boxes=blur_boxes,
            privacy_blur=privacy_blur,
            save_to_db=save_to_db,
            ocr_reader=ocr_reader,
            plate_fallback=plate_fallback,
            overlay_tracks=overlay_tracks,
            detections_summary=detections_summary,
            plate_previews=plate_previews,
            matched_plate_boxes=matched_plate_boxes,
            keep_boxes=keep_boxes,
            events=events,
        )

    # Also run OCR on standalone full-frame plates not already matched to a motorcycle
    for p_idx, fp in enumerate(full_plate_boxes, start=1):
        if any(box_iou(fp, mp) >= 0.4 for mp in matched_plate_boxes):
            continue
        px1, py1, px2, py2 = [max(0, int(round(x))) for x in fp]
        px2, py2 = min(fw, px2), min(fh, py2)
        if px2 - px1 < 8 or py2 - py1 < 6:
            continue
        p_crop = frame[py1:py2, px1:px2]
        with INFERENCE_LOCK:
            p_res = recognize_plate(
                p_crop,
                plate_boxes=[[0, 0, px2 - px1, py2 - py1]],
                ocr_reader=ocr_reader,
                fallback_plate_model=None,
                api_key=PLATE_RECOGNIZER_API_KEY,
            )
        plate_previews.append(
            {
                "label": f"PLATE_{p_idx:02d}",
                "plate_text": p_res["plate_text"],
                "ocr_confidence": p_res["ocr_confidence"],
                "crop_jpeg_bytes": _encode_crop_jpeg(p_crop),
            }
        )

    display_frame = frame.copy()
    if privacy_blur and blur_boxes:
        display_frame = apply_privacy_blur(display_frame, keep_boxes, blur_boxes)
    annotated_full = draw_annotations(display_frame, overlay_tracks, extra_boxes=extra_boxes)
    out_img_path = VIDEOS_DIR / f"snapshot_{src.stem}_{uuid.uuid4().hex[:6]}.jpg"
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img_path), annotated_full)

    return {
        "source_name": src.name,
        "original_path": str(src),
        "annotated_path": str(out_img_path),
        "total_vehicles": len(vehicles),
        "total_motorcycles": len(motorcycles),
        "class_counts": class_counts,
        "detections": detections_summary,
        "plate_previews": plate_previews,
        "violations": events,
        "saved_to_db": save_to_db,
    }


def run_dataset_benchmark(
    test_dir: str | Path = BENCHMARK_TEST_DIR,
    *,
    conf: float = 0.35,
    iou_thresh: float = 0.45,
    max_images: int | None = None,
) -> dict:
    """Evaluate staged custom traffic_helmet_plate.pt against YOLO-format ground truth."""
    root = Path(test_dir)
    img_dir = root / "images"
    lbl_dir = root / "labels"
    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if max_images is not None:
        images = images[:max_images]
    if not images:
        raise FileNotFoundError(f"No benchmark images found in {img_dir}")

    model = get_custom_traffic_model()
    class_stats: dict[str, dict[str, int]] = {
        str(name): {"tp": 0, "fp": 0, "fn": 0} for name in model.names.values()
    }

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        gt_boxes: list[tuple[int, list[float]]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = [float(x) for x in parts[1:]]
                gt_boxes.append(
                    (
                        cid,
                        [
                            (xc - bw / 2) * iw,
                            (yc - bh / 2) * ih,
                            (xc + bw / 2) * iw,
                            (yc + bh / 2) * ih,
                        ],
                    )
                )

        with INFERENCE_LOCK:
            pred = model(img, conf=conf, verbose=False)[0]
        preds: list[tuple[int, float, list[float]]] = []
        if pred.boxes is not None and len(pred.boxes) > 0:
            for b, cid, cf in zip(
                pred.boxes.xyxy.cpu().numpy(),
                pred.boxes.cls.cpu().numpy().astype(int),
                pred.boxes.conf.cpu().numpy(),
            ):
                preds.append((int(cid), float(cf), [float(x) for x in b]))
        preds.sort(key=lambda x: x[1], reverse=True)

        matched_gt: set[int] = set()
        for p_cid, _p_conf, p_box in preds:
            cname = str(model.names.get(p_cid, p_cid))
            best_iou = 0.0
            best_idx = -1
            for g_idx, (g_cid, g_box) in enumerate(gt_boxes):
                if g_idx in matched_gt or g_cid != p_cid:
                    continue
                iou = box_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = g_idx
            if best_idx >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_idx)
                class_stats.setdefault(cname, {"tp": 0, "fp": 0, "fn": 0})["tp"] += 1
            else:
                class_stats.setdefault(cname, {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1

        for g_idx, (g_cid, _g_box) in enumerate(gt_boxes):
            if g_idx not in matched_gt:
                cname = str(model.names.get(g_cid, g_cid))
                class_stats.setdefault(cname, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1

    tp = sum(s["tp"] for s in class_stats.values())
    fp = sum(s["fp"] for s in class_stats.values())
    fn = sum(s["fn"] for s in class_stats.values())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class = {}
    for cname, st in class_stats.items():
        ctp, cfp, cfn = st["tp"], st["fp"], st["fn"]
        cp = ctp / (ctp + cfp) if (ctp + cfp) > 0 else 0.0
        cr = ctp / (ctp + cfn) if (ctp + cfn) > 0 else 0.0
        cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
        per_class[cname] = {
            "precision": round(cp, 4),
            "recall": round(cr, 4),
            "f1": round(cf1, 4),
            "tp": ctp,
            "fp": cfp,
            "fn": cfn,
        }

    return {
        "images_evaluated": len(images),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_class": per_class,
    }


class JobManager:
    """Manages one background video processing job with live preview, feed, and cancellation."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_default_engine()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._starting = False
        self._cancel_event = threading.Event()
        self._active_run_id: int | None = None
        self._latest_preview_jpeg: bytes | None = None
        self._recent_events: deque[dict] = deque(maxlen=25)
        self._last_error: str | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._starting or (self._thread is not None and self._thread.is_alive())

    def get_active_run_id(self) -> int | None:
        with self._lock:
            return self._active_run_id

    def get_latest_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_preview_jpeg

    def get_recent_events(self) -> list[dict]:
        with self._lock:
            return list(self._recent_events)

    def get_last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def cancel(self) -> None:
        self._cancel_event.set()

    def get_status(self, run_id: int | None = None) -> dict | None:
        target_id = run_id or self.get_active_run_id()
        if target_id is None:
            return None
        with get_session(self.engine) as s:
            r = s.get(ProcessingRun, target_id)
            if r is None:
                return None
            return {
                "run_id": r.id,
                "video_name": r.video_name,
                "status": r.status,
                "progress": r.progress,
                "processed_frames": r.processed_frames,
                "total_frames": r.total_frames,
                "processing_fps": r.processing_fps,
                "total_vehicles": r.total_vehicles,
                "total_motorcycles": r.total_motorcycles,
                "total_violations": r.total_violations,
                "output_video_path": r.output_video_path,
                "error_message": r.error_message,
            }

    def start_video_job(
        self,
        *,
        video_path: str | Path,
        camera_id: str = CAMERA_ID,
        camera_location: str = CAMERA_LOCATION,
        target_analysis_fps: float = TARGET_ANALYSIS_FPS,
        every_frame: bool = False,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        low_light: bool = False,
        privacy_blur: bool = True,
        stop_line_y: int | None = None,
        permitted_direction: str | None = None,
        red_light_active: bool = True,
    ) -> int:
        with self._lock:
            if self._starting or (self._thread is not None and self._thread.is_alive()):
                raise RuntimeError("A processing job is already running. Cancel it first.")
            self._starting = True

        try:
            src = Path(video_path)
            cap = cv2.VideoCapture(str(src))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
            cap.release()

            with get_session(self.engine) as s:
                upsert_camera(s, camera_id, camera_id, camera_location, src.name)
                run_row = ProcessingRun(
                    video_name=src.name,
                    camera_id=camera_id,
                    status="running",
                    total_frames=total_frames,
                )
                s.add(run_row)
                s.flush()
                run_id = run_row.id

            def _on_preview(frame_bgr: np.ndarray) -> None:
                ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self._lock:
                        self._latest_preview_jpeg = buf.tobytes()

            def _on_event(ev: dict) -> None:
                with self._lock:
                    self._recent_events.appendleft(ev)

            def _worker() -> None:
                try:
                    process_video(
                        video_path=src,
                        camera_id=camera_id,
                        camera_location=camera_location,
                        target_analysis_fps=target_analysis_fps,
                        every_frame=every_frame,
                        conf_threshold=conf_threshold,
                        low_light=low_light,
                        privacy_blur=privacy_blur,
                        stop_line_y=stop_line_y,
                        permitted_direction=permitted_direction,
                        red_light_active=red_light_active,
                        engine=self.engine,
                        cancel_event=self._cancel_event,
                        preview_callback=_on_preview,
                        event_callback=_on_event,
                        run_id=run_id,
                    )
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)

            with self._lock:
                self._cancel_event.clear()
                self._active_run_id = run_id
                self._latest_preview_jpeg = None
                self._recent_events.clear()
                self._last_error = None
                self._thread = threading.Thread(
                    target=_worker, daemon=True, name=f"video-job-{run_id}"
                )
                self._thread.start()
            return run_id
        finally:
            with self._lock:
                self._starting = False
