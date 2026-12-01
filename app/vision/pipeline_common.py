"""Shared vision pipeline helpers, COCO detection extraction, and ROI model batching."""

import sys
from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from app.config import MAX_FRAME_EDGE
from app.vision.associator import (
    box_center,
    box_iou,
    merge_roi_persons_for_triple_check,
    needs_triple_riding_recheck,
)
from app.vision.models_loader import INFERENCE_LOCK, classify_helmet_label
from app.vision.violation_engine import box_ioa, fuse_helmet_evidence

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


def get_proc_hook(name: str, default: Any) -> Any:
    """Resolve runtime hooks via app.vision.processor when loaded so monkeypatches apply cleanly."""
    proc_mod = sys.modules.get("app.vision.processor")
    if proc_mod is not None and hasattr(proc_mod, name):
        return getattr(proc_mod, name)
    return default


def resize_to_max_edge(frame_bgr: np.ndarray, max_edge: int = MAX_FRAME_EDGE) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return frame_bgr
    scale = max_edge / float(longest)
    return cv2.resize(
        frame_bgr,
        (max(2, round(w * scale) // 2 * 2), max(2, round(h * scale) // 2 * 2)),
    )


def format_vehicle_id(vehicle_type: str, track_id: int) -> str:
    prefix = VEHICLE_PREFIX_MAP.get(vehicle_type, "VEH")
    return f"{prefix}_{track_id:03d}"


def extract_coco_detections(
    result: Any, has_track_ids: bool = True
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


def recheck_triple_riding(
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


def person_in_container(
    container_bbox: Sequence[float], person_bbox: Sequence[float]
) -> bool:
    """Return True when person center lies inside container_bbox (+10% horiz pad) with IoU >= 0.05."""
    cx1, cy1, cx2, cy2 = container_bbox
    cw = max(1.0, cx2 - cx1)
    pcx, pcy = box_center(person_bbox)
    if not (cx1 - 0.10 * cw <= pcx <= cx2 + 0.10 * cw and cy1 <= pcy <= cy2):
        return False
    return box_iou(container_bbox, person_bbox) >= 0.05


def match_persons_inside_box(
    container_bbox: Sequence[float],
    persons: list[dict],
) -> list[dict]:
    """Match COCO person detections falling inside a motorcyclist container box."""
    return [p for p in persons if person_in_container(container_bbox, p["bbox"])]


def run_batched_roi_models(
    crops: list[np.ndarray], custom_model: Any, verify_model: Any
) -> list[tuple[list, list, list]]:
    """Run custom helmet/no-helmet/plate detector (+ optional verifier) in one batched pass each."""
    if not crops:
        return []
    with INFERENCE_LOCK:
        custom_preds = (
            custom_model(crops, conf=0.25, verbose=False)
            if custom_model is not None
            else [None] * len(crops)
        )
        verify_preds = (
            verify_model(crops, conf=0.25, verbose=False)
            if verify_model is not None
            else [None] * len(crops)
        )
    outputs = []
    for c_res, v_res in zip(custom_preds, verify_preds):
        helmets: list[tuple[list[float], float]] = []
        plates: list[list[float]] = []
        v_list: list[tuple[str, float, list[float]]] = []
        if c_res is not None and c_res.boxes is not None and len(c_res.boxes) > 0:
            for b, cid, cf in zip(
                c_res.boxes.xyxy.cpu().numpy(),
                c_res.boxes.cls.cpu().numpy().astype(int),
                c_res.boxes.conf.cpu().numpy(),
            ):
                raw_name = str(custom_model.names.get(cid, ""))
                cname = raw_name.lower()
                box = [float(x) for x in b]
                h_lbl = classify_helmet_label(raw_name)
                if h_lbl == "helmet":
                    helmets.append((box, float(cf)))
                elif h_lbl == "no_helmet":
                    v_list.append(("no_helmet", float(cf), box))
                elif "plate" in cname:
                    plates.append(box)

        if v_res is not None and v_res.boxes is not None and len(v_res.boxes) > 0:
            for b, cid, cf in zip(
                v_res.boxes.xyxy.cpu().numpy(),
                v_res.boxes.cls.cpu().numpy().astype(int),
                v_res.boxes.conf.cpu().numpy(),
            ):
                lbl = classify_helmet_label(str(verify_model.names.get(cid, "")))
                v_list.append((lbl, float(cf), [float(x) for x in b]))

        outputs.append((helmets, plates, v_list))
    return outputs


def rider_head_box(rider_bbox: list[float], roi_offset: tuple[int, int]) -> list[float]:
    """Return the upper-half head/helmet zone of a rider box in ROI-crop coordinates."""
    ox, oy = roi_offset
    rx1, ry1, rx2, ry2 = rider_bbox
    rh = max(1.0, ry2 - ry1)
    return [rx1 - ox, ry1 - oy, rx2 - ox, ry1 + 0.55 * rh - oy]


def evaluate_riders_helmet(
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
        hbox = rider_head_box(rider["bbox"], roi_offset)
        head_boxes.append(hbox)
        r_verdict = fuse_helmet_evidence(helmets, v_list, head_box=hbox)
        if r_verdict == "no_helmet":
            local_confs = [
                c
                for lbl, c, v_box in v_list
                if lbl == "no_helmet" and box_ioa(v_box, hbox) >= 0.35
            ]
            no_helmet_confs.extend(
                local_confs or [c for lbl, c, _ in v_list if lbl == "no_helmet"]
            )
        elif r_verdict == "helmet":
            saw_helmet = True

    # Catch unhelmeted pillions inside the bike ROI even if COCO missed their person box
    for lbl, c, v_box in v_list:
        if lbl != "no_helmet" or any(box_ioa(v_box, hb) >= 0.35 for hb in head_boxes):
            continue
        if fuse_helmet_evidence(helmets, v_list, head_box=v_box) == "no_helmet":
            no_helmet_confs.append(c)

    if no_helmet_confs:
        return "no_helmet", max(no_helmet_confs)
    if saw_helmet:
        return "helmet", 0.0
    return "uncertain", 0.0
