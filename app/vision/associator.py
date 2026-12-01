"""Geometric + velocity-coherence rider-to-motorcycle associator and triple-riding gating."""

from collections.abc import Sequence


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def box_center(b: Sequence[float]) -> tuple[float, float]:
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


def _is_velocity_coherent(
    bike_vel: tuple[float, float] | None,
    person_vel: tuple[float, float] | None,
) -> bool:
    if not bike_vel or not person_vel:
        return True
    b_mag = (bike_vel[0] ** 2 + bike_vel[1] ** 2) ** 0.5
    p_mag = (person_vel[0] ** 2 + person_vel[1] ** 2) ** 0.5
    if b_mag < 3.0 or p_mag < 3.0:
        return True
    dot = (bike_vel[0] * person_vel[0] + bike_vel[1] * person_vel[1]) / (b_mag * p_mag)
    return dot > -0.2


def _person_fits_motorcycle(bike_bbox: Sequence[float], person_bbox: Sequence[float]) -> bool:
    bx1, by1, bx2, by2 = bike_bbox
    px1, py1, px2, py2 = person_bbox
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    pcx, pcy = box_center(person_bbox)

    # Rider center must be horizontally within expanded bike envelope and vertically in rider seat/head zone
    if pcx < bx1 - 0.20 * bw or pcx > bx2 + 0.20 * bw:
        return False
    if pcy < by1 - 0.90 * bh or pcy > by2 + 0.15 * bh:
        return False
    # Feet/lower body must reach down into the bike frame (rejects riders on separate scooters behind)
    if py2 < by1 + 0.10 * bh or py2 > by2 + 0.25 * bh:
        return False

    # Require horizontal overlap or vertical alignment with bike body
    horiz_overlap = min(bx2, px2) - max(bx1, px1)
    if horiz_overlap <= 0 and box_iou(bike_bbox, person_bbox) < 0.02:
        return False
    return True


def _rider_fit_score(bike_bbox: Sequence[float], person_bbox: Sequence[float]) -> float:
    bx1, by1, bx2, by2 = bike_bbox
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    bcx = 0.5 * (bx1 + bx2)
    pcx, _ = box_center(person_bbox)
    py2 = person_bbox[3]
    return (
        box_iou(bike_bbox, person_bbox) * 2.0
        - abs(pcx - bcx) / bw
        - 0.3 * abs(py2 - (by1 + 0.7 * bh)) / bh
    )


def compute_union_roi(
    bike_bbox: Sequence[float],
    riders: list[dict],
    frame_shape: tuple[int, ...],
    pad_ratio: float = 0.15,
) -> list[int]:
    h, w = frame_shape[:2]
    boxes = [bike_bbox] + [r["bbox"] for r in riders]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    pad_x = max(12.0, (x2 - x1) * pad_ratio)
    pad_y = max(12.0, (y2 - y1) * pad_ratio)
    return [
        max(0, int(round(x1 - pad_x))),
        max(0, int(round(y1 - pad_y))),
        min(w, int(round(x2 + pad_x))),
        min(h, int(round(y2 + pad_y))),
    ]


def associate_riders_to_motorcycles(
    motorcycles: list[dict],
    persons: list[dict],
    frame_shape: tuple[int, ...],
    track_velocities: dict[int, tuple[float, float]] | None = None,
) -> list[dict]:
    """Match each detected person exclusively to its best-fitting motorcycle using geometry + velocity coherence."""
    vel_map = track_velocities or {}
    assigned: list[list[dict]] = [[] for _ in motorcycles]

    for person in persons:
        p_tid = person.get("track_id")
        p_vel = vel_map.get(p_tid) if p_tid is not None else None
        best_idx = -1
        best_score = float("-inf")
        for idx, bike in enumerate(motorcycles):
            if not _person_fits_motorcycle(bike["bbox"], person["bbox"]):
                continue
            b_tid = bike.get("track_id")
            b_vel = vel_map.get(b_tid) if b_tid is not None else None
            if not _is_velocity_coherent(b_vel, p_vel):
                continue
            score = _rider_fit_score(bike["bbox"], person["bbox"])
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            assigned[best_idx].append(person)

    results: list[dict] = []
    for bike, matched_riders in zip(motorcycles, assigned):
        roi_bbox = compute_union_roi(bike["bbox"], matched_riders, frame_shape)
        results.append(
            {
                "motorcycle": bike,
                "riders": matched_riders,
                "roi_bbox": roi_bbox,
            }
        )
    return results


def needs_triple_riding_recheck(rider_count: int) -> bool:
    """Smart gating: run low-conf triple-riding ROI check only when initial rider_count == 2."""
    return rider_count == 2


def merge_roi_persons_for_triple_check(
    bike_bbox: Sequence[float],
    existing_riders: list[dict],
    roi_persons: list[dict],
    crop_offset: tuple[int, int],
    iou_dup_thresh: float = 0.45,
    excluded_boxes: Sequence[Sequence[float]] | None = None,
) -> list[dict]:
    """Convert crop-local low-conf person detections to frame coords and deduplicate riders."""
    ox, oy = crop_offset
    merged = list(existing_riders)
    excluded = list(excluded_boxes or ())
    for rp in roi_persons:
        x1, y1, x2, y2 = rp["bbox"]
        global_box = [x1 + ox, y1 + oy, x2 + ox, y2 + oy]
        if not _person_fits_motorcycle(bike_bbox, global_box):
            continue
        if any(box_iou(global_box, ex["bbox"]) >= iou_dup_thresh for ex in merged):
            continue
        if any(box_iou(global_box, eb) >= 0.30 for eb in excluded):
            continue
        merged.append({**rp, "bbox": global_box})
    return merged
