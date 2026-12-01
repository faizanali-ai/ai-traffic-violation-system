"""Video processing pipeline, Frame-1 calibration extraction, and synthetic clip generator."""

import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy import Engine

from app.config import (
    CAMERA_ID,
    CAMERA_LOCATION,
    CONFIDENCE_THRESHOLD,
    MAX_FRAME_EDGE,
    TARGET_ANALYSIS_FPS,
    TRACKER_CONFIG,
    VIDEOS_DIR,
)
from app.db.database import get_default_engine, get_session, upsert_camera, upsert_vehicle
from app.db.models import ProcessingRun, utcnow_naive
from app.vision.associator import associate_riders_to_motorcycles, box_center
from app.vision.evidence import (
    apply_low_light_enhancement,
    apply_privacy_blur,
    draw_annotations,
    transcode_to_h264,
)
from app.vision.models_loader import (
    INFERENCE_LOCK,
    get_coco_image_model,
    get_coco_model,
    get_custom_traffic_model,
    get_helmet_verify_model,
    get_ocr_reader,
    get_plate_fallback_model,
    reset_coco_tracker,
)
from app.vision.persistence_bridge import _compute_file_hash, _persist_violation
from app.vision.pipeline_common import (
    evaluate_riders_helmet,
    extract_coco_detections,
    format_vehicle_id,
    get_proc_hook,
    recheck_triple_riding,
    resize_to_max_edge,
    run_batched_roi_models,
)
from app.vision.violation_engine import BestFrameSelector, SlidingWindowVoter, TrajectoryAnalyzer

_MAX_CLIP_FPS = 12.0


def _detect_red_traffic_light(frame_bgr: np.ndarray, tl_boxes: list[list[float]]) -> bool:
    """Estimate if any detected traffic light has an active red top lamp."""
    h, w = frame_bgr.shape[:2]
    for box in tl_boxes:
        x1, y1, x2, y2 = [max(0, round(v)) for v in box]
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
        frame = resize_to_max_edge(raw_bgr, MAX_FRAME_EDGE)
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
    clip_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clip-enc")
    videos_dir = Path(get_proc_hook("VIDEOS_DIR", VIDEOS_DIR))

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

        coco_model = get_proc_hook("get_coco_model", get_coco_model)()
        coco_det_model = get_proc_hook("get_coco_image_model", get_coco_image_model)()
        custom_model = get_proc_hook("get_custom_traffic_model", get_custom_traffic_model)()
        verify_model = get_proc_hook("get_helmet_verify_model", get_helmet_verify_model)()
        plate_fallback = get_proc_hook("get_plate_fallback_model", get_plate_fallback_model)()
        ocr_reader = get_proc_hook("get_ocr_reader", get_ocr_reader)()
        reset_fn = get_proc_hook("reset_coco_tracker", reset_coco_tracker)
        reset_fn(coco_model)

        effective_fps = native_fps / float(stride)
        win_size = max(5, round(effective_fps * 0.5))
        min_votes = max(3, round(effective_fps * 0.3))
        voter = SlidingWindowVoter(window_size=win_size, min_votes=min_votes)
        best_selector = BestFrameSelector()
        traj_analyzer = TrajectoryAnalyzer(
            stop_line_y=stop_line_y,
            permitted_direction=permitted_direction,
            red_light_active=red_light_active,
            analysis_fps=effective_fps,
            stride=stride,
        )

        # Cap rolling clip buffer to ~12 FPS (~36 frames for 3s) to bound RAM on 60fps streams
        clip_stride = max(1, round(native_fps / _MAX_CLIP_FPS))
        clip_fps = native_fps / float(clip_stride)
        rolling_buffer: deque[np.ndarray] = deque(maxlen=max(10, int(clip_fps * 3)))
        prev_centers: dict[int, tuple[float, float]] = {}
        seen_vehicles: dict[int, str] = {}
        confirmed_violations: dict[int, list[str]] = defaultdict(list)
        plate_cache_boxes: dict[int, tuple[int, list[list[float]]]] = {}
        ocr_latencies: list[float] = []
        plates_recognized = 0
        total_violations = 0

        raw_out_mp4 = videos_dir / f"annotated_run_{run_id}.tmp.mp4"
        final_out_mp4 = videos_dir / f"annotated_run_{run_id}.mp4"
        videos_dir.mkdir(parents=True, exist_ok=True)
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
            if vlabel not in confirmed_violations[tid]:
                confirmed_violations[tid].append(vlabel)
            ev_sum, lat, inserted = _persist_violation(
                engine=db_engine,
                run_id=run_id,
                camera_id=camera_id,
                vehicle_id=vid,
                vehicle_type=vtype,
                violation_type=vlabel,
                confidence_score=vconf,
                rider_count=rider_cnt,
                best_entry=best_selector.get_best(tid),
                best_plate_entry=best_selector.get_best_plate(tid),
                fallback_frame=cur_frame,
                fallback_bbox=cur_bbox,
                fallback_frame_idx=cur_fidx,
                plate_entry=plate_cache_boxes.get(tid),
                rolling_frames=list(rolling_buffer),
                fps=clip_fps,
                privacy_blur=privacy_blur,
                blur_boxes=blur_boxes,
                ocr_reader=ocr_reader,
                fallback_plate_model=plate_fallback,
                source_video_id=source_video_id,
                source_hash=source_hash,
                keep_boxes=keep_boxes,
                clip_executor=clip_executor,
            )
            ocr_latencies.append(lat)
            if inserted:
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

            frame = resize_to_max_edge(raw_bgr, MAX_FRAME_EDGE)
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

            if frame_idx % clip_stride == 0:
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
                vehicles, persons, traffic_lights = extract_coco_detections(track_res, True)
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
                    vid = format_vehicle_id(vtype, tid)
                    seen_vehicles[tid] = vtype
                    vx1, vy1, vx2, vy2 = [max(0, round(x)) for x in veh["bbox"]]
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
                    riders = recheck_triple_riding(
                        coco_det_model, frame, item, excluded_boxes=other_riders
                    )
                    riders_by_tid[tid] = riders
                    rider_cnt = len(riders)
                    bike_keep = [bike["bbox"]] + [r["bbox"] for r in riders]
                    best_selector.update_keep_boxes(tid, frame_idx, bike_keep)

                    if voter.update(tid, "Triple Riding", rider_cnt >= 3):
                        _record_violation(
                            tid=tid,
                            vid=format_vehicle_id("Motorcycle", tid),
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

                batch_outputs = run_batched_roi_models(batch_crops, custom_model, verify_model)
                for item, (helmets, plates, v_list) in zip(batch_items, batch_outputs):
                    tid = item["motorcycle"]["track_id"]
                    rx1, ry1, _, _ = item["roi_bbox"]
                    if plates:
                        frame_plates = [
                            [p[0] + rx1, p[1] + ry1, p[2] + rx1, p[3] + ry1] for p in plates
                        ]
                        plate_cache_boxes[tid] = (frame_idx, frame_plates)
                        best_selector.attach_plate_boxes(tid, frame_idx, frame_plates)

                    verdict, v_conf = evaluate_riders_helmet(
                        item["riders"], helmets, v_list, (rx1, ry1)
                    )
                    if verdict in ("helmet", "no_helmet") and voter.update(
                        tid, "No Helmet", verdict == "no_helmet"
                    ):
                        bike_keep = [item["motorcycle"]["bbox"]] + [
                            r["bbox"] for r in item["riders"]
                        ]
                        _record_violation(
                            tid=tid,
                            vid=format_vehicle_id("Motorcycle", tid),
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
                        "vehicle_id": format_vehicle_id(v["vehicle_type"], v["track_id"]),
                        "bbox": v["bbox"],
                        "label": v["vehicle_type"],
                        "conf": v["conf"],
                        "violation": ", ".join(confirmed_violations[v["track_id"]])
                        if confirmed_violations.get(v["track_id"])
                        else None,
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
            get_proc_hook("reset_coco_tracker", reset_coco_tracker)(coco_model)
        clip_executor.shutdown(wait=True)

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
                vehicle_id=format_vehicle_id(vtype, tid),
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
