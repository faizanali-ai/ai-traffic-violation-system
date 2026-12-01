"""Prepare, validate, quality-filter, and merge YOLO/VOC datasets into a 4-class YOLO dataset.

Canonical classes:
    0: helmet
    1: no_helmet
    2: license_plate
    3: motorcyclist
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import yaml

from scripts._quality import DHashDeduplicator, compute_dhash64, laplacian_variance

_LOGGER = logging.getLogger(__name__)
CANONICAL_CLASSES = ["helmet", "no_helmet", "license_plate", "motorcyclist"]
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_IGNORED_TXT_EXACT = frozenset({"classes.txt", "readme.txt", "notes.txt", "license.txt"})
_HEAD_WORD_RE = re.compile(r"\bhead\b")
_INDIAN_STATE_CODES = frozenset({
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP",
    "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL",
    "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB",
})
_FRAME_SUFFIX_RE = re.compile(r"(?:_frame_\d+|_f\d+|\.rf\.[A-Za-z0-9]+|_\d{4,})$", re.IGNORECASE)

CLASS_ALIASES: dict[str, int] = {
    # 0: helmet
    "with helmet": 0,
    "helmet": 0,
    "wearing helmet": 0,
    "driver with helmet": 0,
    "passenger with helmet": 0,
    "hardhat": 0,
    # 1: no_helmet
    "without helmet": 1,
    "no helmet": 1,
    "nohelmet": 1,
    "driver without helmet": 1,
    "passenger without helmet": 1,
    # 2: license_plate
    "number plate": 2,
    "license plate": 2,
    "licence": 2,
    "plate": 2,
    "lp": 2,
    "numberplate": 2,
    # 3: motorcyclist
    "rider": 3,
    "motorcyclist": 3,
    "motorbike": 3,
    "motorcycle": 3,
    "bike": 3,
    "two wheeler": 3,
}


def _is_ignored_txt(path: Path) -> bool:
    name = path.name.lower()
    return name in _IGNORED_TXT_EXACT or name.startswith("readme")


def map_label_to_canonical_id(raw_label: str) -> int | None:
    """Map heterogeneous dataset class names to canonical 4-class IDs."""
    norm = " ".join(raw_label.strip().lower().replace("-", " ").replace("_", " ").split())
    norm = norm.replace("helemt", "helmet")
    if not norm:
        return None
    if norm in CLASS_ALIASES:
        return CLASS_ALIASES[norm]
    if any(t in norm for t in ("without helmet", "no helmet", "nohelmet")) or _HEAD_WORD_RE.search(
        norm
    ):
        return 1  # no_helmet
    if "helmet" in norm and "headlight" not in norm:
        return 0  # helmet
    if "plate" in norm or "licence" in norm:
        return 2  # license_plate
    compact = re.sub(r"[^A-Z0-9]", "", raw_label.upper())
    if (
        4 <= len(compact) <= 10
        and compact[:2] in _INDIAN_STATE_CODES
        and any(c.isdigit() for c in compact)
    ):
        return 2  # license_plate (e.g. VOC datasets where <name> holds plate text)
    if any(t in norm for t in ("motorcyclist", "rider", "motorbike", "motorcycle", "two wheeler")):
        return 3  # motorcyclist
    return None


def _extract_group_key(source_tag: str, image_path: Path) -> str:
    """Derive a leak-free group key so frames from the same clip/photo stay in one split."""
    stem = image_path.stem
    cleaned = stem.split(".rf.", 1)[0] if ".rf." in stem else stem
    cleaned = _FRAME_SUFFIX_RE.sub("", cleaned)
    return f"{source_tag}:{cleaned or stem}"


def _box_iou_yolo(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-9, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-9, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _check_image_quality(
    img_path: Path,
    stats: dict[str, int],
    deduper: DHashDeduplicator,
    *,
    strict_quality: bool = True,
    min_image_edge: int = 128,
) -> tuple[bool, int, int]:
    img = cv2.imread(str(img_path))
    if img is None or img.size == 0:
        stats["dropped_corrupt_images"] += 1
        return False, 0, 0
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        stats["dropped_corrupt_images"] += 1
        return False, w, h

    if strict_quality:
        if min(h, w) < min_image_edge:
            stats["dropped_tiny_images"] += 1
            return False, w, h
        mean_luma = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        if mean_luma < 12.0 or mean_luma > 248.0:
            stats["dropped_exposure_images"] += 1
            return False, w, h
        if laplacian_variance(img) < 25.0:
            stats["dropped_blurry_images"] += 1
            return False, w, h
        if deduper.seen_or_add(compute_dhash64(img)):
            stats["dropped_dhash_duplicates"] += 1
            return False, w, h

    return True, w, h


def _validate_yolo_box(
    xc: float,
    yc: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
    stats: dict[str, int],
    *,
    strict_quality: bool = True,
) -> tuple[float, float, float, float] | None:
    if not all(math.isfinite(v) for v in (xc, yc, w, h)):
        stats["dropped_bad_boxes"] += 1
        return None
    if w <= 0.0 or h <= 0.0 or w > 1.0 or h > 1.0 or xc < 0.0 or xc > 1.0 or yc < 0.0 or yc > 1.0:
        stats["dropped_bad_boxes"] += 1
        return None
    x1 = max(0.0, xc - w / 2.0)
    y1 = max(0.0, yc - h / 2.0)
    x2 = min(1.0, xc + w / 2.0)
    y2 = min(1.0, yc + h / 2.0)
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.0 or bh <= 0.0:
        stats["dropped_bad_boxes"] += 1
        return None

    if strict_quality:
        px_w = bw * float(img_w)
        px_h = bh * float(img_h)
        if px_w < 10.0 or px_h < 10.0 or (bw * bh) < 0.0002:
            stats["dropped_tiny_boxes"] += 1
            return None
        aspect = max(px_w / max(1e-6, px_h), px_h / max(1e-6, px_w))
        if aspect > 12.0:
            stats["dropped_extreme_aspect_boxes"] += 1
            return None

    return (
        round((x1 + x2) / 2.0, 6),
        round((y1 + y2) / 2.0, 6),
        round(bw, 6),
        round(bh, 6),
    )


def _dedup_image_boxes(
    boxes: list[tuple[int, float, float, float, float]],
    stats: dict[str, int],
) -> list[tuple[int, float, float, float, float]]:
    kept: list[tuple[int, float, float, float, float]] = []
    for box in boxes:
        cid = box[0]
        coords = (box[1], box[2], box[3], box[4])
        if any(k[0] == cid and _box_iou_yolo(coords, (k[1], k[2], k[3], k[4])) >= 0.85 for k in kept):
            stats["dropped_duplicate_boxes"] += 1
            continue
        kept.append(box)
    return kept


def _load_yolo_names(root: Path, fallback_root: Path | None = None) -> dict[int, str]:
    yaml_cands = [root / "data.yaml", root / "dataset.yaml"] + sorted(root.glob("*.yaml"))
    for cand in yaml_cands:
        if cand.is_file():
            cfg = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            if isinstance(cfg, dict) and "names" in cfg:
                names = cfg["names"]
                if isinstance(names, list):
                    return {idx: str(name) for idx, name in enumerate(names)}
                if isinstance(names, dict):
                    return {int(k): str(v) for k, v in names.items()}
    classes_txt = root / "classes.txt"
    if classes_txt.is_file():
        lines = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return dict(enumerate(lines))
    check_name = (fallback_root or root).name.lower()
    if "plate" in check_name:
        _LOGGER.info("No YAML/classes.txt in %s; mapping class 0 -> license_plate.", root)
        return {0: "license_plate"}
    return dict(enumerate(CANONICAL_CLASSES))


def _discover_yolo_subroots(root: Path) -> list[tuple[Path, Path, dict[int, str]]]:
    """Auto-detect nested YOLO data.yaml trees, images/labels pairs (including split typos), or flat dirs."""
    discovered: list[tuple[Path, Path, dict[int, str]]] = []
    seen_img_dirs: set[Path] = set()

    yaml_roots = [root]
    for yml in sorted(root.rglob("*.yaml")):
        cfg = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        if isinstance(cfg, dict) and "names" in cfg and yml.parent not in yaml_roots:
            yaml_roots.append(yml.parent)

    for subroot in yaml_roots:
        names = _load_yolo_names(subroot, fallback_root=root)
        candidates: list[tuple[Path, Path]] = []
        if (subroot / "images").is_dir() and (subroot / "labels").is_dir():
            candidates.append((subroot / "images", subroot / "labels"))
        for child in sorted(subroot.iterdir()):
            if child.is_dir() and (child / "images").is_dir() and (child / "labels").is_dir():
                candidates.append((child / "images", child / "labels"))
        for img_d, lbl_d in candidates:
            resolved = img_d.resolve()
            if resolved not in seen_img_dirs:
                seen_img_dirs.add(resolved)
                effective_names = _load_yolo_names(lbl_d, fallback_root=root) if (lbl_d / "classes.txt").is_file() else names
                discovered.append((img_d, lbl_d, effective_names))

    for d in sorted({root, *[p.parent for p in root.rglob("*.txt") if not _is_ignored_txt(p)]}):
        if not d.is_dir():
            continue
        resolved = d.resolve()
        if resolved in seen_img_dirs:
            continue
        has_imgs = any(p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES for p in d.iterdir())
        has_txts = any(
            p.is_file() and p.suffix.lower() == ".txt" and not _is_ignored_txt(p)
            for p in d.iterdir()
        )
        if has_imgs and has_txts:
            seen_img_dirs.add(resolved)
            discovered.append((d, d, _load_yolo_names(d, fallback_root=root)))

    return discovered


def _parse_class_overrides(raw_specs: list[str] | None) -> dict[str, dict[int, int]]:
    """Parse specs like 'indian_helmet_yolo=0:license_plate,1:no_helmet,...'."""
    overrides: dict[str, dict[int, int]] = {}
    for spec in raw_specs or []:
        if "=" not in spec:
            continue
        dir_key, mapping_str = spec.split("=", 1)
        cls_map: dict[int, int] = {}
        for pair in mapping_str.split(","):
            if ":" not in pair:
                continue
            raw_id_str, target_name = pair.split(":", 1)
            target_id = map_label_to_canonical_id(target_name)
            if target_id is not None:
                cls_map[int(raw_id_str.strip())] = target_id
        if cls_map:
            overrides[dir_key.strip()] = cls_map
    return overrides


def _collect_yolo_source(
    root: Path,
    source_idx: int,
    stats: dict[str, int],
    deduper: DHashDeduplicator,
    *,
    strict_quality: bool = True,
    min_image_edge: int = 128,
    class_override: dict[int, int] | None = None,
    plate_only: bool = False,
) -> tuple[list[dict], int]:
    samples: list[dict] = []
    dropped_here = 0
    for img_dir, lbl_dir, names_map in _discover_yolo_subroots(root):
        class_id_map = (
            class_override
            if class_override is not None
            else {cid: map_label_to_canonical_id(cname) for cid, cname in names_map.items()}
        )
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            ok, iw, ih = _check_image_quality(
                img_path,
                stats,
                deduper,
                strict_quality=strict_quality,
                min_image_edge=min_image_edge,
            )
            if not ok:
                dropped_here += 1
                continue

            boxes: list[tuple[int, float, float, float, float]] = []
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    if parts:
                        stats["dropped_bad_boxes"] += 1
                    continue
                try:
                    raw_cid = int(parts[0])
                    xc, yc, bw, bh = (float(x) for x in parts[1:])
                except ValueError:
                    stats["dropped_bad_boxes"] += 1
                    continue
                mapped_cid = class_id_map.get(raw_cid)
                if mapped_cid is None:
                    stats["dropped_unmapped_classes"] += 1
                    continue
                valid = _validate_yolo_box(
                    xc, yc, bw, bh, iw, ih, stats, strict_quality=strict_quality
                )
                if valid is not None:
                    boxes.append((mapped_cid, *valid))

            boxes = _dedup_image_boxes(boxes, stats)
            if not boxes:
                stats["dropped_empty_positives"] += 1
                dropped_here += 1
                continue
            samples.append(
                {
                    "image_path": img_path,
                    "boxes": boxes,
                    "group": _extract_group_key(f"yolo{source_idx}", img_path),
                    "is_negative": False,
                    "plate_only": plate_only,
                    "source_name": root.name,
                }
            )
    return samples, dropped_here


def _find_voc_image(xml_path: Path, filename_text: str | None) -> Path | None:
    stem = xml_path.stem
    search_dirs = [
        xml_path.parent,
        xml_path.parent.parent / "JPEGImages",
        xml_path.parent.parent / "images",
    ]
    if filename_text:
        fname = Path(filename_text).name
        for d in search_dirs:
            cand = d / fname
            if cand.is_file() and cand.suffix.lower() in _IMAGE_SUFFIXES:
                return cand
    for d in search_dirs:
        if not d.is_dir():
            continue
        for suf in _IMAGE_SUFFIXES:
            for cand in (d / f"{stem}{suf}", d / f"{stem}{suf.upper()}"):
                if cand.is_file():
                    return cand
    return None


def _collect_voc_source(
    root: Path,
    source_idx: int,
    stats: dict[str, int],
    deduper: DHashDeduplicator,
    *,
    strict_quality: bool = True,
    min_image_edge: int = 128,
    plate_only: bool = False,
) -> tuple[list[dict], int]:
    samples: list[dict] = []
    seen_images: set[Path] = set()
    dropped_here = 0
    for xml_path in sorted(root.rglob("*.xml")):
        try:
            xml_root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            stats["dropped_corrupt_images"] += 1
            dropped_here += 1
            continue

        img_path = _find_voc_image(xml_path, xml_root.findtext("filename"))
        if img_path is None or img_path.resolve() in seen_images:
            continue
        seen_images.add(img_path.resolve())

        ok, iw, ih = _check_image_quality(
            img_path,
            stats,
            deduper,
            strict_quality=strict_quality,
            min_image_edge=min_image_edge,
        )
        if not ok:
            dropped_here += 1
            continue

        boxes: list[tuple[int, float, float, float, float]] = []
        for obj in xml_root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            mapped_cid = map_label_to_canonical_id(name)
            if mapped_cid is None:
                stats["dropped_unmapped_classes"] += 1
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                stats["dropped_bad_boxes"] += 1
                continue
            try:
                xmin = float(bnd.findtext("xmin", "0"))
                ymin = float(bnd.findtext("ymin", "0"))
                xmax = float(bnd.findtext("xmax", "0"))
                ymax = float(bnd.findtext("ymax", "0"))
            except ValueError:
                stats["dropped_bad_boxes"] += 1
                continue
            xc = ((xmin + xmax) * 0.5) / float(iw)
            yc = ((ymin + ymax) * 0.5) / float(ih)
            bw = (xmax - xmin) / float(iw)
            bh = (ymax - ymin) / float(ih)
            valid = _validate_yolo_box(
                xc, yc, bw, bh, iw, ih, stats, strict_quality=strict_quality
            )
            if valid is not None:
                boxes.append((mapped_cid, *valid))

        boxes = _dedup_image_boxes(boxes, stats)
        if not boxes:
            stats["dropped_empty_positives"] += 1
            dropped_here += 1
            continue
        samples.append(
            {
                "image_path": img_path,
                "boxes": boxes,
                "group": _extract_group_key(f"voc{source_idx}", img_path),
                "is_negative": False,
                "plate_only": plate_only,
                "source_name": root.name,
            }
        )
    return samples, dropped_here


def _load_motorcycle_detector(model_path: Path | None = None) -> Any:
    from ultralytics import YOLO

    from app.config import COCO_MODEL_PATH

    target = model_path or COCO_MODEL_PATH
    return YOLO(str(target))


def _image_has_motorcycle(detector: Any, img_path: Path) -> bool:
    img = cv2.imread(str(img_path))
    if img is None:
        return False
    try:
        preds = detector(img, classes=[3], conf=0.35, verbose=False)
    except TypeError:
        preds = detector(img)
    if not preds:
        return False
    boxes = getattr(preds[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return False
    cls_vals = boxes.cls.cpu().numpy().astype(int).tolist() if hasattr(boxes.cls, "cpu") else list(boxes.cls)
    return any(int(c) == 3 for c in cls_vals)


def sample_video_frames(
    videos_dir: Path,
    out_frames_dir: Path,
    *,
    every_n_frames: int = 30,
    max_per_video: int = 25,
) -> list[Path]:
    """Sample frames from videos into out_frames_dir (never auto-labeled)."""
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    if not videos_dir.is_dir():
        return saved
    for vid in sorted(videos_dir.iterdir()):
        if not vid.is_file() or vid.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
            continue
        if vid.name.startswith("annotated_run_") or vid.name.endswith(".tmp.mp4"):
            continue
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            continue
        idx = 0
        count = 0
        try:
            while count < max_per_video:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % max(1, every_n_frames) == 0:
                    dest = out_frames_dir / f"{vid.stem}_frame_{idx:05d}.jpg"
                    cv2.imwrite(str(dest), frame)
                    saved.append(dest)
                    count += 1
                idx += 1
        finally:
            cap.release()
    return saved


def _split_groups(
    samples: list[dict],
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in samples:
        grouped[item["group"]].append(item)

    keys = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    n = len(keys)
    splits: dict[str, list[dict]] = {"train": [], "valid": [], "test": []}
    if n == 0:
        return splits
    if n < 3:
        splits["train"].extend(item for k in keys for item in grouped[k])
        return splits

    n_val = max(1, round(n * val_ratio))
    n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
    n_train = max(1, n - n_val - n_test)
    while n_train + n_val + n_test > n:
        if n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            n_test -= 1

    for k in keys[:n_train]:
        splits["train"].extend(grouped[k])
    for k in keys[n_train : n_train + n_val]:
        splits["valid"].extend(grouped[k])
    for k in keys[n_train + n_val :]:
        splits["test"].extend(grouped[k])
    return splits


def _emit_train_rider_rois(
    src_img: Path,
    dest_stem: str,
    boxes: list[tuple[int, float, float, float, float]],
    img_out: Path,
    lbl_out: Path,
    min_image_edge: int = 128,
) -> tuple[int, dict[int, int]]:
    """Emit padded zoomed motorcyclist crops with remapped child boxes for train split only."""
    moto_boxes = [b for b in boxes if b[0] == 3]
    child_boxes = [b for b in boxes if b[0] in (0, 1, 2)]
    if not moto_boxes or not child_boxes:
        return 0, {}

    img = cv2.imread(str(src_img))
    if img is None or img.size == 0:
        return 0, {}
    ih, iw = img.shape[:2]
    emitted = 0
    added_counts: dict[int, int] = defaultdict(int)

    for m_idx, (_, mxc, myc, mbw, mbh) in enumerate(moto_boxes):
        mx1 = (mxc - mbw / 2.0) * iw
        my1 = (myc - mbh / 2.0) * ih
        mx2 = (mxc + mbw / 2.0) * iw
        my2 = (myc + mbh / 2.0) * ih
        pad_x = max(12.0, (mx2 - mx1) * 0.15)
        pad_y = max(12.0, (my2 - my1) * 0.15)
        rx1 = max(0, round(mx1 - pad_x))
        ry1 = max(0, round(my1 - pad_y))
        rx2 = min(iw, round(mx2 + pad_x))
        ry2 = min(ih, round(my2 + pad_y))
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 32 or rh < 32:
            continue

        remapped: list[tuple[int, float, float, float, float]] = []
        for cid, xc, yc, bw, bh in [moto_boxes[m_idx], *child_boxes]:
            bx1 = (xc - bw / 2.0) * iw
            by1 = (yc - bh / 2.0) * ih
            bx2 = (xc + bw / 2.0) * iw
            by2 = (yc + bh / 2.0) * ih
            b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            ix1 = max(float(rx1), bx1)
            iy1 = max(float(ry1), by1)
            ix2 = min(float(rx2), bx2)
            iy2 = min(float(ry2), by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / b_area < 0.40:
                continue
            nxc = ((ix1 + ix2) * 0.5 - rx1) / float(rw)
            nyc = ((iy1 + iy2) * 0.5 - ry1) / float(rh)
            nbw = (ix2 - ix1) / float(rw)
            nbh = (iy2 - iy1) / float(rh)
            if nbw > 0.01 and nbh > 0.01:
                remapped.append((cid, round(nxc, 6), round(nyc, 6), round(nbw, 6), round(nbh, 6)))

        if sum(1 for b in remapped if b[0] in (0, 1, 2)) == 0:
            continue

        crop = img[ry1:ry2, rx1:rx2]
        if min(crop.shape[:2]) < min_image_edge:
            scale = float(min_image_edge) / float(min(crop.shape[:2]))
            crop = cv2.resize(
                crop,
                (max(min_image_edge, round(rw * scale)), max(min_image_edge, round(rh * scale))),
                interpolation=cv2.INTER_CUBIC,
            )

        roi_stem = f"{dest_stem}_roi_{m_idx:02d}"
        cv2.imwrite(str(img_out / f"{roi_stem}.jpg"), crop)
        lbl_lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in remapped]
        (lbl_out / f"{roi_stem}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")
        for cid, *_ in remapped:
            added_counts[cid] += 1
        emitted += 1

    return emitted, dict(added_counts)


def prepare_custom_datasets(
    *,
    yolo_dirs: list[Path] | None = None,
    voc_dirs: list[Path] | None = None,
    plate_only_dirs: list[Path] | None = None,
    plate_only_yolo_dirs: list[Path] | None = None,
    plate_only_voc_dirs: list[Path] | None = None,
    negatives_dir: Path | None = None,
    videos_dir: Path | None = None,
    negative_videos_dir: Path | None = None,
    output_dir: Path,
    negative_ratio: float = 0.10,
    min_image_edge: int = 128,
    max_plate_only_images: int = 600,
    exclude_motorcycles_in_plate_only: bool = True,
    motorcycle_detector: Any = None,
    yolo_class_overrides: list[str] | None = None,
    strict_quality: bool = True,
    emit_rider_rois: bool = False,
    seed: int = 42,
) -> dict:
    """Merge, quality-filter, deduplicate, balance plate-only sources, group-split, and emit data.yaml."""
    stats = {
        "dropped_corrupt_images": 0,
        "dropped_tiny_images": 0,
        "dropped_blurry_images": 0,
        "dropped_exposure_images": 0,
        "dropped_dhash_duplicates": 0,
        "dropped_bad_boxes": 0,
        "dropped_tiny_boxes": 0,
        "dropped_extreme_aspect_boxes": 0,
        "dropped_duplicate_boxes": 0,
        "dropped_unmapped_classes": 0,
        "dropped_empty_positives": 0,
        "dropped_plate_only_with_motorcycle": 0,
        "dropped_plate_only_capped": 0,
        "plate_only_kept": 0,
        "negatives_included": 0,
        "train_rider_rois_emitted": 0,
        "to_label_video_frames": 0,
    }
    deduper = DHashDeduplicator(max_hamming=4)
    overrides = _parse_class_overrides(yolo_class_overrides)
    per_source_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"kept": 0, "dropped": 0})

    positives: list[dict] = []
    for idx, ydir in enumerate(yolo_dirs or []):
        yp = Path(ydir)
        cls_ov = overrides.get(yp.name) or overrides.get(str(yp))
        items, dropped = _collect_yolo_source(
            yp,
            idx,
            stats,
            deduper,
            strict_quality=strict_quality,
            min_image_edge=min_image_edge,
            class_override=cls_ov,
            plate_only=False,
        )
        positives.extend(items)
        per_source_counts[yp.name]["kept"] += len(items)
        per_source_counts[yp.name]["dropped"] += dropped

    for idx, vdir in enumerate(voc_dirs or []):
        vp = Path(vdir)
        items, dropped = _collect_voc_source(
            vp,
            idx,
            stats,
            deduper,
            strict_quality=strict_quality,
            min_image_edge=min_image_edge,
            plate_only=False,
        )
        positives.extend(items)
        per_source_counts[vp.name]["kept"] += len(items)
        per_source_counts[vp.name]["dropped"] += dropped

    # Collect plate-only datasets separately so we can filter motorcycles and balance class counts
    p_yolo = list(plate_only_yolo_dirs or [])
    p_voc = list(plate_only_voc_dirs or [])
    for pdir in plate_only_dirs or []:
        pp = Path(pdir)
        if any(pp.rglob("*.xml")):
            p_voc.append(pp)
        else:
            p_yolo.append(pp)

    plate_candidates: list[dict] = []
    for idx, ydir in enumerate(p_yolo):
        yp = Path(ydir)
        cls_ov = overrides.get(yp.name) or overrides.get(str(yp))
        items, dropped = _collect_yolo_source(
            yp,
            1000 + idx,
            stats,
            deduper,
            strict_quality=strict_quality,
            min_image_edge=min_image_edge,
            class_override=cls_ov,
            plate_only=True,
        )
        plate_candidates.extend(items)
        per_source_counts[yp.name]["dropped"] += dropped

    for idx, vdir in enumerate(p_voc):
        vp = Path(vdir)
        items, dropped = _collect_voc_source(
            vp,
            1000 + idx,
            stats,
            deduper,
            strict_quality=strict_quality,
            min_image_edge=min_image_edge,
            plate_only=True,
        )
        plate_candidates.extend(items)
        per_source_counts[vp.name]["dropped"] += dropped

    if plate_candidates:
        rng_plate = random.Random(seed)
        rng_plate.shuffle(plate_candidates)
        detector = None
        if exclude_motorcycles_in_plate_only:
            detector = motorcycle_detector or _load_motorcycle_detector()

        clean_plate_samples: list[dict] = []
        for item in plate_candidates:
            if max_plate_only_images >= 0 and len(clean_plate_samples) >= max_plate_only_images:
                stats["dropped_plate_only_capped"] += 1
                per_source_counts[item["source_name"]]["dropped"] += 1
                continue
            if detector is not None and _image_has_motorcycle(detector, item["image_path"]):
                stats["dropped_plate_only_with_motorcycle"] += 1
                per_source_counts[item["source_name"]]["dropped"] += 1
                continue
            clean_plate_samples.append(item)
            per_source_counts[item["source_name"]]["kept"] += 1

        stats["plate_only_kept"] = len(clean_plate_samples)
        positives.extend(clean_plate_samples)

    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # Verified empty-road negative sources (image dir + verified vehicle-free negative videos)
    negatives: list[dict] = []
    neg_candidates: list[Path] = []
    if negatives_dir and Path(negatives_dir).is_dir():
        neg_candidates.extend(
            p for p in sorted(Path(negatives_dir).rglob("*")) if p.suffix.lower() in _IMAGE_SUFFIXES
        )
    if negative_videos_dir and Path(negative_videos_dir).is_dir():
        neg_vid_frames_dir = out / "_neg_vid_frames_tmp"
        neg_candidates.extend(
            sample_video_frames(Path(negative_videos_dir), neg_vid_frames_dir)
        )

    if neg_candidates and negative_ratio > 0:
        max_negs = max(1, round(len(positives) * negative_ratio)) if positives else len(neg_candidates)
        rng = random.Random(seed)
        rng.shuffle(neg_candidates)
        for p in neg_candidates:
            if len(negatives) >= max_negs:
                break
            ok, _, _ = _check_image_quality(
                p, stats, deduper, strict_quality=strict_quality, min_image_edge=min_image_edge
            )
            if not ok:
                continue
            negatives.append(
                {
                    "image_path": p,
                    "boxes": [],
                    "group": _extract_group_key("neg", p),
                    "is_negative": True,
                }
            )
    stats["negatives_included"] = len(negatives)

    all_samples = positives + negatives
    splits = _split_groups(all_samples, seed=seed)

    split_summary: dict[str, dict] = {}
    class_counts: Counter[str] = Counter()
    per_split_classes: dict[str, dict[str, int]] = {}

    for split_name, items in splits.items():
        img_out = out / split_name / "images"
        lbl_out = out / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        s_boxes = 0
        s_negs = 0
        s_class_counts: Counter[str] = Counter()
        for idx, item in enumerate(items):
            src_img = Path(item["image_path"])
            has_collision = (lbl_out / f"{src_img.stem}.txt").exists() or any(
                img_out.glob(f"{src_img.stem}.*")
            )
            dest_stem = f"{src_img.stem}_{idx:05d}" if has_collision else src_img.stem
            shutil.copy2(src_img, img_out / f"{dest_stem}{src_img.suffix.lower()}")
            lbl_lines = []
            for cid, xc, yc, bw, bh in item["boxes"]:
                lbl_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                cname = CANONICAL_CLASSES[cid]
                class_counts[cname] += 1
                s_class_counts[cname] += 1
                s_boxes += 1
            if item["is_negative"]:
                s_negs += 1
            (lbl_out / f"{dest_stem}.txt").write_text(
                "\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8"
            )

            if emit_rider_rois and split_name == "train" and item["boxes"]:
                roi_cnt, roi_cls = _emit_train_rider_rois(
                    src_img,
                    dest_stem,
                    item["boxes"],
                    img_out,
                    lbl_out,
                    min_image_edge=min_image_edge,
                )
                stats["train_rider_rois_emitted"] += roi_cnt
                for r_cid, r_n in roi_cls.items():
                    cname = CANONICAL_CLASSES[r_cid]
                    class_counts[cname] += r_n
                    s_class_counts[cname] += r_n
                    s_boxes += r_n

        per_split_classes[split_name] = {c: int(s_class_counts.get(c, 0)) for c in CANONICAL_CLASSES}
        split_summary[split_name] = {
            "images": len(items) + (stats["train_rider_rois_emitted"] if split_name == "train" else 0),
            "boxes": s_boxes,
            "negatives": s_negs,
            "class_counts": per_split_classes[split_name],
        }

    tmp_neg_dir = out / "_neg_vid_frames_tmp"
    if tmp_neg_dir.exists():
        shutil.rmtree(tmp_neg_dir)

    if videos_dir:
        sampled = sample_video_frames(Path(videos_dir), out / "to_label")
        stats["to_label_video_frames"] = len(sampled)

    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CANONICAL_CLASSES),
        "names": dict(enumerate(CANONICAL_CLASSES)),
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Post-build sanity warnings & class balance ratio
    warnings: list[str] = []
    missing_classes: dict[str, list[str]] = {}
    for split_check in ("train", "test"):
        zero_cls = [c for c in CANONICAL_CLASSES if per_split_classes[split_check][c] == 0]
        if zero_cls:
            missing_classes[split_check] = zero_cls
            msg = f"Split '{split_check}' has 0 boxes for classes: {', '.join(zero_cls)}"
            warnings.append(msg)
            _LOGGER.warning(msg)
    if split_summary["test"]["images"] < 100:
        msg = f"Holdout 'test' split has only {split_summary['test']['images']} images (< 100 recommended)."
        warnings.append(msg)
        _LOGGER.warning(msg)

    train_vals = [per_split_classes["train"][c] for c in CANONICAL_CLASSES]
    max_cls = max(train_vals) if train_vals else 0
    min_cls = min(train_vals) if train_vals else 0
    class_balance_ratio = round(max_cls / float(max(1, min_cls)), 2) if max_cls > 0 else 0.0
    if min_cls > 0 and class_balance_ratio > 4.0:
        msg = f"Train class imbalance ratio {class_balance_ratio:.2f}:1 exceeds 4:1 target."
        warnings.append(msg)
        _LOGGER.warning(msg)

    report = {
        "canonical_classes": CANONICAL_CLASSES,
        "total_images": sum(s["images"] for s in split_summary.values()),
        "splits": split_summary,
        "class_balance": {c: int(class_counts.get(c, 0)) for c in CANONICAL_CLASSES},
        "class_balance_ratio": class_balance_ratio,
        "per_source_counts": dict(per_source_counts),
        "missing_classes": missing_classes,
        "warnings": warnings,
        **stats,
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Merge, quality-filter & audit YOLO/VOC datasets into a unified 4-class YOLO dataset."
    )
    parser.add_argument(
        "--yolo-dir",
        action="extend",
        nargs="+",
        default=[],
        type=Path,
        help="One or more input YOLO dataset roots",
    )
    parser.add_argument(
        "--voc-dir",
        action="extend",
        nargs="+",
        default=[],
        type=Path,
        help="One or more input Pascal VOC dataset roots",
    )
    parser.add_argument(
        "--plate-only-dir",
        action="extend",
        nargs="+",
        default=[],
        type=Path,
        help="One or more plate-only YOLO/VOC dirs (filtered for motorcycles & capped for balance)",
    )
    parser.add_argument(
        "--yolo-class-map",
        action="append",
        default=[],
        help="Explicit class override e.g. indian_helmet_yolo=0:license_plate,1:no_helmet,2:helmet,3:helmet,4:motorcyclist",
    )
    parser.add_argument(
        "--negatives-dir",
        type=Path,
        default=None,
        help="Directory of verified empty-road negative images",
    )
    parser.add_argument(
        "--negative-videos-dir",
        type=Path,
        default=None,
        help="Directory of verified vehicle-free background videos for hard negatives",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=None,
        help="Optional unlabeled traffic videos dir (exports frames strictly to to_label/)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/custom_dataset"), help="Output dataset dir")
    parser.add_argument("--negative-ratio", type=float, default=0.10, help="Target fraction of hard negatives")
    parser.add_argument("--min-image-edge", type=int, default=128, help="Minimum allowed image edge px (default: 128)")
    parser.add_argument("--max-plate-only-images", type=int, default=600, help="Cap kept plate-only images (default: 600)")
    parser.add_argument(
        "--exclude-motorcycles-in-plate-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run yolo26s.pt on plate-only datasets and skip images containing motorcycles (default: True)",
    )
    parser.add_argument(
        "--no-quality-gate",
        action="store_true",
        help="Disable strict dHash/blur/tiny-image/tiny-box quality filters",
    )
    parser.add_argument(
        "--emit-rider-rois",
        action="store_true",
        help="Emit zoomed motorcyclist ROI crops with remapped child boxes into train split only",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    args = parser.parse_args()

    report = prepare_custom_datasets(
        yolo_dirs=args.yolo_dir,
        voc_dirs=args.voc_dir,
        plate_only_dirs=args.plate_only_dir,
        yolo_class_overrides=args.yolo_class_map,
        negatives_dir=args.negatives_dir,
        videos_dir=args.videos_dir,
        negative_videos_dir=args.negative_videos_dir,
        output_dir=args.output_dir,
        negative_ratio=args.negative_ratio,
        min_image_edge=args.min_image_edge,
        max_plate_only_images=args.max_plate_only_images,
        exclude_motorcycles_in_plate_only=args.exclude_motorcycles_in_plate_only,
        strict_quality=not args.no_quality_gate,
        emit_rider_rois=args.emit_rider_rois,
        seed=args.seed,
    )
    print("=== Custom 4-Class Dataset Audit Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
