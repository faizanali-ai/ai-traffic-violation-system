"""Prepare, validate, and merge raw YOLO/VOC traffic datasets into a 4-class YOLO dataset.

Canonical classes:
    0: helmet
    1: no_helmet
    2: license_plate
    3: motorcyclist
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

CANONICAL_CLASSES = ["helmet", "no_helmet", "license_plate", "motorcyclist"]
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_HEAD_WORD_RE = re.compile(r"\bhead\b")
_FRAME_SUFFIX_RE = re.compile(r"(?:_frame_\d+|_f\d+|\.rf\.[A-Za-z0-9]+|_\d{4,})$", re.IGNORECASE)


def map_label_to_canonical_id(raw_label: str) -> int | None:
    """Map heterogeneous dataset class names to canonical 4-class IDs."""
    norm = " ".join(raw_label.strip().lower().replace("-", " ").replace("_", " ").split())
    if not norm:
        return None
    if any(t in norm for t in ("without", "no helmet", "nohelmet")) or _HEAD_WORD_RE.search(norm):
        return 1  # no_helmet
    if "helmet" in norm or "hardhat" in norm:
        return 0  # helmet
    if "plate" in norm or norm == "lp":
        return 2  # license_plate
    if any(t in norm for t in ("motorcyclist", "rider", "scooterist", "biker")):
        return 3  # motorcyclist
    return None


def _extract_group_key(source_tag: str, image_path: Path) -> str:
    """Derive a leak-free group key so frames from the same clip/photo stay in one split."""
    stem = image_path.stem
    cleaned = _FRAME_SUFFIX_RE.sub("", stem)
    # Strip trailing Roboflow/dataset suffixes like _jpg.rf...
    if ".rf." in stem:
        cleaned = stem.split(".rf.", 1)[0]
    cleaned = _FRAME_SUFFIX_RE.sub("", cleaned)
    return f"{source_tag}:{cleaned or stem}"


def _is_valid_image(img_path: Path) -> tuple[bool, int, int]:
    img = cv2.imread(str(img_path))
    if img is None or img.size == 0:
        return False, 0, 0
    h, w = img.shape[:2]
    return (h >= 8 and w >= 8), w, h


def _validate_yolo_box(
    xc: float, yc: float, w: float, h: float
) -> tuple[float, float, float, float] | None:
    if not all(math.isfinite(v) for v in (xc, yc, w, h)):
        return None
    if w <= 0.002 or h <= 0.002 or w > 1.0 or h > 1.0:
        return None
    if xc < 0.0 or xc > 1.0 or yc < 0.0 or yc > 1.0:
        return None
    x1 = max(0.0, xc - w / 2.0)
    y1 = max(0.0, yc - h / 2.0)
    x2 = min(1.0, xc + w / 2.0)
    y2 = min(1.0, yc + h / 2.0)
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0.002 or bh <= 0.002:
        return None
    return (
        round((x1 + x2) / 2.0, 6),
        round((y1 + y2) / 2.0, 6),
        round(bw, 6),
        round(bh, 6),
    )


def _load_yolo_names(root: Path) -> dict[int, str]:
    for cand in (root / "data.yaml", root / "dataset.yaml"):
        if cand.is_file():
            cfg = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            names = cfg.get("names", {})
            if isinstance(names, list):
                return {idx: str(name) for idx, name in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
    classes_txt = root / "classes.txt"
    if classes_txt.is_file():
        lines = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return dict(enumerate(lines))
    return dict(enumerate(CANONICAL_CLASSES))


def _collect_yolo_source(
    root: Path, source_idx: int, stats: dict[str, int]
) -> list[dict]:
    names_map = _load_yolo_names(root)
    class_id_map = {cid: map_label_to_canonical_id(cname) for cid, cname in names_map.items()}
    samples: list[dict] = []

    pair_dirs: list[tuple[Path, Path]] = []
    if (root / "images").is_dir() and (root / "labels").is_dir():
        pair_dirs.append((root / "images", root / "labels"))
    for sub in ("train", "valid", "val", "test"):
        if (root / sub / "images").is_dir() and (root / sub / "labels").is_dir():
            pair_dirs.append((root / sub / "images", root / sub / "labels"))

    for img_dir, lbl_dir in pair_dirs:
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            ok, _, _ = _is_valid_image(img_path)
            if not ok:
                stats["dropped_corrupt_images"] += 1
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes: list[tuple[int, float, float, float, float]] = []
            if lbl_path.is_file():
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
                    valid = _validate_yolo_box(xc, yc, bw, bh)
                    if valid is None:
                        stats["dropped_bad_boxes"] += 1
                        continue
                    boxes.append((mapped_cid, *valid))
            if not boxes:
                stats["dropped_empty_positives"] += 1
                continue
            samples.append(
                {
                    "image_path": img_path,
                    "boxes": boxes,
                    "group": _extract_group_key(f"yolo{source_idx}", img_path),
                    "is_negative": False,
                }
            )
    return samples


def _collect_voc_source(root: Path, source_idx: int, stats: dict[str, int]) -> list[dict]:
    ann_dir = root / "Annotations"
    img_dir = root / "JPEGImages" if (root / "JPEGImages").is_dir() else (root / "images")
    if not ann_dir.is_dir() or not img_dir.is_dir():
        return []

    img_lookup = {
        p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES
    }
    samples: list[dict] = []
    for xml_path in sorted(ann_dir.glob("*.xml")):
        img_path = img_lookup.get(xml_path.stem)
        if img_path is None:
            continue
        ok, iw, ih = _is_valid_image(img_path)
        if not ok:
            stats["dropped_corrupt_images"] += 1
            continue
        try:
            tree = ET.parse(xml_path)
            xml_root = tree.getroot()
        except ET.ParseError:
            stats["dropped_corrupt_images"] += 1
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
            valid = _validate_yolo_box(xc, yc, bw, bh)
            if valid is None:
                stats["dropped_bad_boxes"] += 1
                continue
            boxes.append((mapped_cid, *valid))

        if not boxes:
            stats["dropped_empty_positives"] += 1
            continue
        samples.append(
            {
                "image_path": img_path,
                "boxes": boxes,
                "group": _extract_group_key(f"voc{source_idx}", img_path),
                "is_negative": False,
            }
        )
    return samples


def sample_video_frames(
    videos_dir: Path,
    out_frames_dir: Path,
    *,
    every_n_frames: int = 30,
    max_per_video: int = 25,
) -> list[Path]:
    """Sample frames from raw traffic videos for manual labeling or hard-negative review."""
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

    train_keys = keys[:n_train]
    val_keys = keys[n_train : n_train + n_val]
    test_keys = keys[n_train + n_val :]

    for k in train_keys:
        splits["train"].extend(grouped[k])
    for k in val_keys:
        splits["valid"].extend(grouped[k])
    for k in test_keys:
        splits["test"].extend(grouped[k])
    return splits


def prepare_custom_datasets(
    *,
    yolo_dirs: list[Path] | None = None,
    voc_dirs: list[Path] | None = None,
    negatives_dir: Path | None = None,
    videos_dir: Path | None = None,
    output_dir: Path,
    negative_ratio: float = 0.10,
    seed: int = 42,
) -> dict:
    """Merge, validate, split by group (80/10/10), and emit YOLO data.yaml + audit report."""
    stats = {
        "dropped_corrupt_images": 0,
        "dropped_bad_boxes": 0,
        "dropped_unmapped_classes": 0,
        "dropped_empty_positives": 0,
        "negatives_included": 0,
        "sampled_video_frames": 0,
    }

    positives: list[dict] = []
    for idx, ydir in enumerate(yolo_dirs or []):
        positives.extend(_collect_yolo_source(Path(ydir), idx, stats))
    for idx, vdir in enumerate(voc_dirs or []):
        positives.extend(_collect_voc_source(Path(vdir), idx, stats))

    negatives: list[dict] = []
    if negatives_dir and Path(negatives_dir).is_dir() and negative_ratio > 0:
        neg_candidates = [
            p
            for p in sorted(Path(negatives_dir).rglob("*"))
            if p.suffix.lower() in _IMAGE_SUFFIXES
        ]
        max_negs = max(1, round(len(positives) * negative_ratio)) if positives else len(neg_candidates)
        rng = random.Random(seed)
        rng.shuffle(neg_candidates)
        for p in neg_candidates[:max_negs]:
            ok, _, _ = _is_valid_image(p)
            if not ok:
                stats["dropped_corrupt_images"] += 1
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

    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)

    split_summary: dict[str, dict[str, int]] = {}
    class_counts: Counter[str] = Counter()
    for split_name, items in splits.items():
        img_out = out / split_name / "images"
        lbl_out = out / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        s_boxes = 0
        s_negs = 0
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
                class_counts[CANONICAL_CLASSES[cid]] += 1
                s_boxes += 1
            if item["is_negative"]:
                s_negs += 1
            (lbl_out / f"{dest_stem}.txt").write_text(
                "\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8"
            )
        split_summary[split_name] = {
            "images": len(items),
            "boxes": s_boxes,
            "negatives": s_negs,
        }

    if videos_dir:
        sampled = sample_video_frames(Path(videos_dir), out / "unlabeled_video_frames")
        stats["sampled_video_frames"] = len(sampled)

    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CANONICAL_CLASSES),
        "names": dict(enumerate(CANONICAL_CLASSES)),
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    report = {
        "canonical_classes": CANONICAL_CLASSES,
        "total_images": len(all_samples),
        "splits": split_summary,
        "class_balance": {c: int(class_counts.get(c, 0)) for c in CANONICAL_CLASSES},
        **stats,
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge & audit YOLO/VOC datasets into unified 4-class YOLO dataset."
    )
    parser.add_argument("--yolo-dir", action="append", default=[], type=Path, help="Input YOLO dataset root")
    parser.add_argument("--voc-dir", action="append", default=[], type=Path, help="Input Pascal VOC root")
    parser.add_argument("--negatives-dir", type=Path, default=None, help="Directory of empty-road negatives")
    parser.add_argument("--videos-dir", type=Path, default=None, help="Optional raw videos dir for frame sampling")
    parser.add_argument("--output-dir", type=Path, default=Path("data/custom_dataset"), help="Output dataset dir")
    parser.add_argument("--negative-ratio", type=float, default=0.10, help="Target fraction of hard negatives")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    args = parser.parse_args()

    report = prepare_custom_datasets(
        yolo_dirs=args.yolo_dir,
        voc_dirs=args.voc_dir,
        negatives_dir=args.negatives_dir,
        videos_dir=args.videos_dir,
        output_dir=args.output_dir,
        negative_ratio=args.negative_ratio,
        seed=args.seed,
    )
    print("=== Custom 4-Class Dataset Audit Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
