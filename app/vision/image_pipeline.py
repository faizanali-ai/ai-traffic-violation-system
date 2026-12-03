"""Single-image analysis pipeline with independent violation checks and vehicle upserts."""

import uuid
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
    PLATE_RECOGNIZER_API_KEY,
    VIDEOS_DIR,
)
from app.db.database import get_default_engine, get_session, upsert_camera, upsert_vehicle
from app.vision.anpr import recognize_plate
from app.vision.associator import (
    associate_riders_to_motorcycles,
    box_iou,
    needs_triple_riding_recheck,
)
from app.vision.evidence import apply_low_light_enhancement, apply_privacy_blur, draw_annotations
from app.vision.models_loader import (
    INFERENCE_LOCK,
    classify_helmet_label,
    get_coco_image_model,
    get_custom_traffic_model,
    get_ocr_reader,
)
from app.vision.persistence_bridge import (
    _compute_file_hash,
    _map_frame_plates_to_veh_crop,
    _persist_violation,
)
from app.vision.pipeline_common import (
    evaluate_riders_helmet,
    extract_coco_detections,
    format_vehicle_id,
    get_proc_hook,
    match_persons_inside_box,
    person_in_container,
    recheck_triple_riding,
    resize_to_max_edge,
    run_batched_roi_models,
)
from app.vision.violation_engine import box_ioa, fuse_helmet_evidence


def _encode_crop_jpeg(crop_bgr: np.ndarray | None) -> bytes | None:
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    ok_enc, buf = cv2.imencode(".jpg", crop_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes() if ok_enc else None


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


def _evaluate_bike_compliance(
    rider_count: int,
    helmet_verdict: str,
) -> tuple[list[str], str]:
    """Evaluate Triple Riding and No Helmet independently and derive display status."""
    viols: list[str] = []
    if rider_count >= 3:
        viols.append("Triple Riding")
    if helmet_verdict == "no_helmet":
        viols.append("No Helmet")

    if viols:
        return viols, ", ".join(viols)
    if helmet_verdict == "helmet":
        return [], "Safe (Helmet)"
    return [], "Uncertain"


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
    violations_for_bike: list[str],
    helmet_status: str,
    frame_plates: list[list[float]],
    bike_keep_boxes: list[list[float]],
    blur_boxes: list[list[float]],
    privacy_blur: bool,
    save_to_db: bool,
    ocr_reader: Any,
    overlay_tracks: list[dict],
    detections_summary: list[dict],
    plate_previews: list[dict],
    matched_plate_boxes: list[list[float]],
    keep_boxes: list[list[float]],
    events: list[dict],
    orig_img: Any = None,
    coord_scale: tuple[float, float] = (1.0, 1.0),
) -> None:
    """Run ANPR once for a single-image motorcycle/motorcyclist and emit overlays, previews, and violations."""
    matched_plate_boxes.extend(frame_plates)
    sx, sy = coord_scale
    use_orig = orig_img is not None and (sx > 1.01 or sy > 1.01)
    src_img = orig_img if use_orig else frame
    sh, sw = src_img.shape[:2]
    bx1 = max(0, round(bbox[0] * (sx if use_orig else 1.0)))
    by1 = max(0, round(bbox[1] * (sy if use_orig else 1.0)))
    bx2 = min(sw, round(bbox[2] * (sx if use_orig else 1.0)))
    by2 = min(sh, round(bbox[3] * (sy if use_orig else 1.0)))
    veh_crop = src_img[by1:by2, bx1:bx2]

    if use_orig:
        scaled_bbox = [bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]
        scaled_plates = [[p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy] for p in frame_plates]
        local_plates = _map_frame_plates_to_veh_crop((0, scaled_plates), 0, scaled_bbox)
    else:
        local_plates = _map_frame_plates_to_veh_crop((0, frame_plates), 0, bbox)
    api_key = get_proc_hook("PLATE_RECOGNIZER_API_KEY", PLATE_RECOGNIZER_API_KEY)
    anpr_res = recognize_plate(
        veh_crop,
        plate_boxes=local_plates,
        ocr_reader=ocr_reader,
        fallback_plate_model=None,
        api_key=api_key,
    )

    combined_viol = ", ".join(violations_for_bike) if violations_for_bike else None
    overlay_tracks.append(
        {
            "track_id": track_id,
            "vehicle_id": vehicle_id,
            "bbox": bbox,
            "label": overlay_label,
            "conf": det_conf,
            "violation": combined_viol,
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

    source_video_id = f"img_{src_stem}"
    if not violations_for_bike:
        if save_to_db:
            with get_session(db_engine) as s:
                upsert_vehicle(
                    s,
                    vehicle_id=vehicle_id,
                    vehicle_type="Motorcycle",
                    registration_number=anpr_res["plate_text"],
                    source_video_id=source_video_id,
                )
        return

    keep_boxes.extend(bike_keep_boxes)
    for viol_label in violations_for_bike:
        if save_to_db:
            ev_sum, _, _ = _persist_violation(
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
                fallback_plate_model=None,
                source_video_id=source_video_id,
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

    orig_img = apply_low_light_enhancement(img) if low_light else img
    frame = resize_to_max_edge(orig_img, MAX_FRAME_EDGE)
    coord_scale = (
        orig_img.shape[1] / max(1, frame.shape[1]),
        orig_img.shape[0] / max(1, frame.shape[0]),
    )

    db_engine = engine or get_default_engine()
    if save_to_db:
        with get_session(db_engine) as s:
            upsert_camera(s, camera_id, camera_id, camera_location, src.name)

    coco_det_model = get_proc_hook("get_coco_image_model", get_coco_image_model)()
    custom_model = get_proc_hook("get_custom_traffic_model", get_custom_traffic_model)()
    ocr_reader = get_proc_hook("get_ocr_reader", get_ocr_reader)()
    videos_dir = Path(get_proc_hook("VIDEOS_DIR", VIDEOS_DIR))

    with INFERENCE_LOCK:
        det = coco_det_model(
            frame, classes=[0, 1, 2, 3, 5, 7], conf=conf_threshold, iou=0.50, verbose=False
        )[0]
        full_custom = (
            custom_model(frame, conf=max(0.25, conf_threshold * 0.8), iou=0.50, verbose=False)[0]
            if custom_model is not None
            else None
        )

    vehicles, persons, _ = extract_coco_detections(det, has_track_ids=False)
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
    full_no_helmet_boxes: list[tuple[list[float], float]] = []
    all_motorcyclists: list[tuple[list[float], float]] = []
    raw_motorcyclists: list[tuple[list[float], float]] = []
    matched_rider_boxes = [r["bbox"] for it in assoc_list for r in it["riders"]]
    if full_custom is not None and full_custom.boxes is not None and len(full_custom.boxes) > 0:
        for b, cid, cf in zip(
            full_custom.boxes.xyxy.cpu().numpy(),
            full_custom.boxes.cls.cpu().numpy().astype(int),
            full_custom.boxes.conf.cpu().numpy(),
        ):
            raw_cname = str(custom_model.names.get(cid, ""))
            cname = raw_cname.lower()
            bbox = [float(x) for x in b]
            h_lbl = classify_helmet_label(raw_cname)
            if h_lbl == "helmet":
                class_counts["helmet"] = class_counts.get("helmet", 0) + 1
                extra_boxes.append({"bbox": bbox, "label": "helmet", "conf": float(cf), "kind": "helmet"})
                full_helmet_boxes.append((bbox, float(cf)))
            elif h_lbl == "no_helmet":
                class_counts["no_helmet"] = class_counts.get("no_helmet", 0) + 1
                extra_boxes.append({"bbox": bbox, "label": "no_helmet", "conf": float(cf), "kind": "violation"})
                full_no_helmet_boxes.append((bbox, float(cf)))
            elif "plate" in cname:
                class_counts["license_plate"] = class_counts.get("license_plate", 0) + 1
                extra_boxes.append({"bbox": bbox, "label": cname, "conf": float(cf), "kind": cname})
                full_plate_boxes.append(bbox)
            elif "motorcyclist" in cname:
                class_counts["motorcyclist"] = class_counts.get("motorcyclist", 0) + 1
                all_motorcyclists.append((bbox, float(cf)))
                already_covered = any(
                    box_iou(bbox, m["bbox"]) >= 0.15 for m in motorcycles
                ) or any(box_iou(bbox, rb) >= 0.30 for rb in matched_rider_boxes)
                if not already_covered:
                    raw_motorcyclists.append((bbox, float(cf)))

    # NMS-style deduplication among unmatched motorcyclist detections
    unmatched_motorcyclists: list[tuple[list[float], float]] = []
    for bbox, cf in sorted(raw_motorcyclists, key=lambda x: x[1], reverse=True):
        if not any(box_iou(bbox, kept_b) >= 0.50 for kept_b, _ in unmatched_motorcyclists):
            unmatched_motorcyclists.append((bbox, cf))

    source_video_id = f"img_{src.stem}"
    other_vehicles: list[tuple[str, str]] = []
    for idx, v in enumerate(vehicles):
        if v["vehicle_type"] != "Motorcycle" and not any(
            box_iou(v["bbox"], mb) >= 0.35 for mb, _ in unmatched_motorcyclists
        ):
            vid = format_vehicle_id(v["vehicle_type"], idx + 1)
            other_vehicles.append((vid, v["vehicle_type"]))
            extra_boxes.append(
                {
                    "bbox": v["bbox"],
                    "label": vid,
                    "conf": v["conf"],
                    "kind": "vehicle",
                }
            )
    if save_to_db and other_vehicles:
        with get_session(db_engine) as s:
            for vid, vtype in other_vehicles:
                upsert_vehicle(
                    s,
                    vehicle_id=vid,
                    vehicle_type=vtype,
                    source_video_id=source_video_id,
                )

    crops = []
    crop_items = []
    for idx, item in enumerate(assoc_list):
        rx1, ry1, rx2, ry2 = item["roi_bbox"]
        rcrop = frame[ry1:ry2, rx1:rx2]
        if rcrop.size > 0:
            crops.append(rcrop)
            crop_items.append((idx + 1, item))

    batch_out = run_batched_roi_models(crops, custom_model)
    events: list[dict] = []
    overlay_tracks: list[dict] = []
    detections_summary: list[dict] = []
    plate_previews: list[dict] = []
    matched_plate_boxes: list[list[float]] = []
    blur_boxes = [p["bbox"] for p in persons]
    keep_boxes: list[list[float]] = []

    for (idx, item), (helmets, plates, v_list) in zip(crop_items, batch_out):
        bike = item["motorcycle"]
        vid = format_vehicle_id("Motorcycle", idx)
        other_riders = [
            r["bbox"]
            for other in assoc_list
            if other["motorcycle"] is not bike
            for r in other["riders"]
        ]
        riders = recheck_triple_riding(
            coco_det_model, frame, item, excluded_boxes=other_riders
        )
        rx1, ry1, _, _ = item["roi_bbox"]

        if riders:
            verdict, _ = evaluate_riders_helmet(riders, helmets, v_list, (rx1, ry1))
        else:
            extra_helmets = list(helmets)
            for hb, hc in full_helmet_boxes:
                if box_ioa(hb, bike["bbox"]) >= 0.50 or any(
                    box_ioa(hb, mb) >= 0.50 and box_iou(mb, bike["bbox"]) >= 0.15
                    for mb, _ in all_motorcyclists
                ):
                    extra_helmets.append(
                        ([hb[0] - rx1, hb[1] - ry1, hb[2] - rx1, hb[3] - ry1], hc)
                    )
            verdict = _evaluate_unassociated_helmet(extra_helmets, v_list)

        violations_for_bike, helmet_status = _evaluate_bike_compliance(len(riders), verdict)

        frame_plates = [[p[0] + rx1, p[1] + ry1, p[2] + rx1, p[3] + ry1] for p in plates]
        for fp in full_plate_boxes:
            if box_ioa(fp, bike["bbox"]) >= 0.50:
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
            violations_for_bike=violations_for_bike,
            helmet_status=helmet_status,
            frame_plates=frame_plates,
            bike_keep_boxes=[bike["bbox"]] + [r["bbox"] for r in riders],
            blur_boxes=blur_boxes,
            privacy_blur=privacy_blur,
            save_to_db=save_to_db,
            ocr_reader=ocr_reader,
            overlay_tracks=overlay_tracks,
            detections_summary=detections_summary,
            plate_previews=plate_previews,
            matched_plate_boxes=matched_plate_boxes,
            keep_boxes=keep_boxes,
            events=events,
            orig_img=orig_img,
            coord_scale=coord_scale,
        )

    # Fallback for close-up/scooter motorcyclists detected by custom model when COCO missed Motorcycle
    fh, fw = frame.shape[:2]
    next_bike_idx = len(crop_items) + 1
    fallback_moto_count = 0
    for m_idx, (mbox, mconf) in enumerate(unmatched_motorcyclists, start=next_bike_idx):
        mx1, my1, mx2, my2 = [max(0, round(x)) for x in mbox]
        mx2, my2 = min(fw, mx2), min(fh, my2)
        if mx2 <= mx1 or my2 <= my1:
            continue
        my1_pad = max(0, my1 - int(0.08 * (my2 - my1)))
        mcrop = frame[my1_pad:my2, mx1:mx2]
        if mcrop.size == 0:
            continue
        fallback_moto_count += 1
        vid = format_vehicle_id("Motorcycle", m_idx)
        local_helmets = [
            ([hb[0] - mx1, hb[1] - my1_pad, hb[2] - mx1, hb[3] - my1_pad], hc)
            for hb, hc in full_helmet_boxes
            if box_ioa(hb, mbox) >= 0.50
        ]
        v_list: list[tuple[str, float, list[float]]] = [
            ("no_helmet", nhc, [nhb[0] - mx1, nhb[1] - my1_pad, nhb[2] - mx1, nhb[3] - my1_pad])
            for nhb, nhc in full_no_helmet_boxes
            if box_ioa(nhb, mbox) >= 0.50
        ]

        riders = match_persons_inside_box(mbox, persons)
        if needs_triple_riding_recheck(len(riders)):
            riders = recheck_triple_riding(
                coco_det_model,
                frame,
                {
                    "motorcycle": {"bbox": mbox},
                    "riders": riders,
                    "roi_bbox": [mx1, my1_pad, mx2, my2],
                },
                fit_fn=person_in_container,
            )

        if riders:
            verdict, _ = evaluate_riders_helmet(riders, local_helmets, v_list, (mx1, my1_pad))
        else:
            verdict = _evaluate_unassociated_helmet(local_helmets, v_list)
        violations_for_bike, helmet_status = _evaluate_bike_compliance(len(riders), verdict)

        m_plates = [fp for fp in full_plate_boxes if box_ioa(fp, mbox) >= 0.50]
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
            violations_for_bike=violations_for_bike,
            helmet_status=helmet_status,
            frame_plates=m_plates,
            bike_keep_boxes=[mbox] + [r["bbox"] for r in riders],
            blur_boxes=blur_boxes,
            privacy_blur=privacy_blur,
            save_to_db=save_to_db,
            ocr_reader=ocr_reader,
            overlay_tracks=overlay_tracks,
            detections_summary=detections_summary,
            plate_previews=plate_previews,
            matched_plate_boxes=matched_plate_boxes,
            keep_boxes=keep_boxes,
            events=events,
            orig_img=orig_img,
            coord_scale=coord_scale,
        )

    # Also run OCR on standalone full-frame plates not already matched to a motorcycle
    api_key = get_proc_hook("PLATE_RECOGNIZER_API_KEY", PLATE_RECOGNIZER_API_KEY)
    sx, sy = coord_scale
    use_orig = sx > 1.01 or sy > 1.01
    p_src = orig_img if use_orig else frame
    ph, pw = p_src.shape[:2]
    for p_idx, fp in enumerate(full_plate_boxes, start=1):
        if any(box_iou(fp, mp) >= 0.4 for mp in matched_plate_boxes):
            continue
        px1 = max(0, round(fp[0] * (sx if use_orig else 1.0)))
        py1 = max(0, round(fp[1] * (sy if use_orig else 1.0)))
        px2 = min(pw, round(fp[2] * (sx if use_orig else 1.0)))
        py2 = min(ph, round(fp[3] * (sy if use_orig else 1.0)))
        if px2 - px1 < 8 or py2 - py1 < 6:
            continue
        p_crop = p_src[py1:py2, px1:px2]
        p_res = recognize_plate(
            p_crop,
            plate_boxes=[[0, 0, px2 - px1, py2 - py1]],
            ocr_reader=ocr_reader,
            fallback_plate_model=None,
            api_key=api_key,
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
    out_img_path = videos_dir / f"snapshot_{src.stem}_{uuid.uuid4().hex[:6]}.jpg"
    videos_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img_path), annotated_full)

    return {
        "source_name": src.name,
        "original_path": str(src),
        "annotated_path": str(out_img_path),
        "total_vehicles": len(vehicles) + fallback_moto_count,
        "total_motorcycles": len(motorcycles) + fallback_moto_count,
        "class_counts": class_counts,
        "detections": detections_summary,
        "plate_previews": plate_previews,
        "violations": events,
        "saved_to_db": save_to_db,
    }
