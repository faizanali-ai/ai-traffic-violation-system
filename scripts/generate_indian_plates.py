"""Generate synthetic 1-line and 2-line Indian HSRP plates and merge quality-filtered real crops."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from scripts._quality import DHashDeduplicator, compute_dhash64, laplacian_variance

INDIAN_STATE_CODES = (
    "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP",
    "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ",
    "NL", "OD", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB",
)
_SERIES_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
_PLATE_ALNUM_RE = re.compile(r"[^A-Z0-9]")
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
)


def _clean_plate(text: str) -> str:
    return _PLATE_ALNUM_RE.sub("", text.upper())


def _is_valid_indian_plate_text(text: str) -> bool:
    return (
        4 <= len(text) <= 10
        and any(ch.isalpha() for ch in text)
        and any(ch.isdigit() for ch in text)
    )


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _sample_indian_plate_parts(rng: random.Random) -> tuple[str, str]:
    state = rng.choice(INDIAN_STATE_CODES)
    rto = f"{rng.randint(1, 89):02d}"
    series_len = rng.choice((1, 2, 2, 2))
    series = "".join(rng.choice(_SERIES_LETTERS) for _ in range(series_len))
    number = f"{rng.randint(1, 9999):04d}"
    return f"{state}{rto}", f"{series}{number}"


def _render_base_plate(
    line1: str, line2: str, *, two_line: bool, commercial: bool, rng: random.Random
) -> np.ndarray:
    bg_rgb = (242, 198, 38) if commercial else (242, 244, 247)
    w, h = (180, 96) if two_line else (280, 66)
    img = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)

    draw.rectangle([1, 1, w - 2, h - 2], outline=(35, 38, 45), width=2)
    draw.rectangle([3, 3, 22, h - 4], fill=(22, 72, 168))
    draw.ellipse([30, 8, 35, 13], fill=(95, 100, 110))
    draw.ellipse([w - 16, 8, w - 11, 13], fill=(95, 100, 110))

    if two_line:
        font = _load_font(rng.randint(30, 35))
        draw.text((34, 8), line1, fill=(18, 20, 24), font=font)
        draw.text((30, 48), line2, fill=(18, 20, 24), font=font)
    else:
        font = _load_font(rng.randint(32, 38))
        draw.text((30, 14), f"{line1} {line2}", fill=(18, 20, 24), font=font)

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _apply_plate_degradations(
    img_bgr: np.ndarray, rng: random.Random, np_rng: np.random.Generator
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    dx = w * 0.05
    dy = h * 0.08
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32(
        [
            [rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - rng.uniform(0, dx), rng.uniform(0, dy)],
            [w - rng.uniform(0, dx), h - rng.uniform(0, dy)],
            [rng.uniform(0, dx), h - rng.uniform(0, dy)],
        ]
    )
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(img_bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if rng.random() < 0.55:
        k = rng.choice((3, 5))
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            np.fill_diagonal(kernel, 1.0 / k)
        warped = cv2.filter2D(warped, -1, kernel)

    if rng.random() < 0.40:
        overlay = warped.copy()
        gx = rng.randint(20, max(25, w - 20))
        cv2.circle(overlay, (gx, rng.randint(5, h - 5)), rng.randint(14, 34), (255, 255, 255), -1)
        alpha = rng.uniform(0.12, 0.32)
        warped = cv2.addWeighted(overlay, alpha, warped, 1.0 - alpha, 0)

    brightness = rng.uniform(0.55, 1.15)
    warped = np.clip(warped.astype(np.float32) * brightness, 0, 255)
    noise_std = rng.uniform(2.0, 12.0)
    noise = np_rng.normal(0.0, noise_std, size=warped.shape).astype(np.float32)
    noisy = np.clip(warped + noise, 0, 255).astype(np.uint8)

    resized = cv2.resize(noisy, (140, 70), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 92)])
    if ok:
        decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if decoded is not None:
            return decoded
    return resized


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


def _filter_real_plate_crop(
    crop_bgr: np.ndarray | None,
    raw_text: str,
    stats: dict[str, int],
    deduper: DHashDeduplicator,
) -> tuple[np.ndarray, str, int] | None:
    cleaned = _clean_plate(raw_text)
    if not _is_valid_indian_plate_text(cleaned):
        stats["real_dropped_invalid_text"] += 1
        return None
    if crop_bgr is None or crop_bgr.size == 0:
        stats["real_dropped_small"] += 1
        return None
    ch, cw = crop_bgr.shape[:2]
    if ch < 16 or cw < 40:
        stats["real_dropped_small"] += 1
        return None
    if laplacian_variance(crop_bgr) < 20.0:
        stats["real_dropped_blur"] += 1
        return None
    dh = compute_dhash64(crop_bgr)
    if deduper.seen_or_add(dh):
        stats["real_dropped_dup_dhash"] += 1
        return None
    return crop_bgr, cleaned, dh


def generate_indian_plates_dataset(
    *,
    output_dir: Path,
    num_samples: int = 10000,
    two_line_ratio: float = 0.45,
    real_csv: Path | None = None,
    real_dir: Path | None = None,
    real_voc_dirs: list[Path] | None = None,
    real_upsample: int = 1,
    seed: int = 42,
) -> dict:
    """Generate synthetic 1-line & 2-line Indian HSRP plates and merge quality-filtered real crops."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
    img_out = out / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    records: list[tuple[str, str, bool]] = []
    two_line_cnt = 0
    one_line_cnt = 0

    for idx in range(num_samples):
        line1, line2 = _sample_indian_plate_parts(rng)
        plate_text = f"{line1}{line2}"
        two_line = rng.random() < two_line_ratio
        commercial = rng.random() < 0.25
        base = _render_base_plate(line1, line2, two_line=two_line, commercial=commercial, rng=rng)
        final_img = _apply_plate_degradations(base, rng, np_rng)
        rel_path = f"images/syn_{idx:06d}.jpg"
        cv2.imwrite(str(out / rel_path), final_img)
        records.append((rel_path, plate_text, False))
        if two_line:
            two_line_cnt += 1
        else:
            one_line_cnt += 1

    real_stats = {
        "real_dropped_small": 0,
        "real_dropped_blur": 0,
        "real_dropped_dup_dhash": 0,
        "real_dropped_invalid_text": 0,
    }
    deduper = DHashDeduplicator(max_hamming=4)
    real_items: list[tuple[np.ndarray, str, int, str]] = []

    if real_csv and Path(real_csv).is_file():
        csv_p = Path(real_csv)
        with csv_p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                raw_p = Path(row["image_path"])
                src_p = raw_p if raw_p.is_file() else (csv_p.parent / raw_p)
                if not src_p.is_file():
                    continue
                crop = cv2.imread(str(src_p))
                filtered = _filter_real_plate_crop(crop, row.get("plate_text", ""), real_stats, deduper)
                if filtered is not None:
                    c_img, c_txt, dh = filtered
                    real_items.append((c_img, c_txt, dh, f"csv:{src_p.stem}"))

    if real_dir and Path(real_dir).is_dir():
        for p in sorted(Path(real_dir).iterdir()):
            if p.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            crop = cv2.imread(str(p))
            filtered = _filter_real_plate_crop(crop, p.stem.split("_")[0], real_stats, deduper)
            if filtered is not None:
                c_img, c_txt, dh = filtered
                real_items.append((c_img, c_txt, dh, f"dir:{p.stem}"))

    for voc_root in real_voc_dirs or []:
        vp = Path(voc_root)
        if not vp.is_dir():
            continue
        for xml_path in sorted(vp.rglob("*.xml")):
            try:
                xml_root = ET.parse(xml_path).getroot()
            except ET.ParseError:
                continue
            img_path = _find_voc_image(xml_path, xml_root.findtext("filename"))
            if img_path is None:
                continue
            full_img = cv2.imread(str(img_path))
            if full_img is None or full_img.size == 0:
                continue
            ih, iw = full_img.shape[:2]
            for obj in xml_root.findall("object"):
                plate_txt = (obj.findtext("plate") or obj.findtext("text") or obj.findtext("name") or "").strip()
                bnd = obj.find("bndbox")
                if bnd is None:
                    continue
                try:
                    x1 = max(0, round(float(bnd.findtext("xmin", "0"))))
                    y1 = max(0, round(float(bnd.findtext("ymin", "0"))))
                    x2 = min(iw, round(float(bnd.findtext("xmax", "0"))))
                    y2 = min(ih, round(float(bnd.findtext("ymax", "0"))))
                except ValueError:
                    continue
                crop = full_img[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else None
                filtered = _filter_real_plate_crop(crop, plate_txt, real_stats, deduper)
                if filtered is not None:
                    c_img, c_txt, dh = filtered
                    real_items.append((c_img, c_txt, dh, f"voc:{img_path.stem}"))

    # Split real crops 80/10/10 deterministically by dHash/source BEFORE train-only upsampling
    real_items.sort(key=lambda item: (item[2], item[3]))
    rng.shuffle(real_items)
    rn = len(real_items)
    rn_val = max(1, int(rn * 0.10)) if rn >= 10 else 0
    rn_test = max(1, int(rn * 0.10)) if rn >= 10 else 0
    real_train_items = real_items[: rn - rn_val - rn_test]
    real_val_items = real_items[rn - rn_val - rn_test : rn - rn_test]
    real_test_items = real_items[rn - rn_test :] if rn_test else []

    real_cnt = 0
    real_records: list[tuple[str, str, bool]] = []
    real_split_records: dict[str, list[tuple[str, str, bool]]] = {"train": [], "val": [], "test": []}
    for split_name, subset, reps in (
        ("train", real_train_items, max(1, real_upsample)),
        ("val", real_val_items, 1),
        ("test", real_test_items, 1),
    ):
        for crop_bgr, txt, _, _ in subset:
            resized = cv2.resize(crop_bgr, (140, 70), interpolation=cv2.INTER_CUBIC)
            r_idx = real_cnt
            real_cnt += 1
            for rep in range(reps):
                rel_path = f"images/real_{r_idx:05d}_{rep}.jpg"
                cv2.imwrite(str(out / rel_path), resized)
                rec = (rel_path, txt, True)
                real_split_records[split_name].append(rec)
                real_records.append(rec)

    rng.shuffle(records)
    n = len(records)
    n_val = max(1, int(n * 0.10)) if n >= 10 else 0
    n_test = max(1, int(n * 0.10)) if n >= 10 else 0
    syn_splits = {
        "train": records[: n - n_val - n_test],
        "val": records[n - n_val - n_test : n - n_test],
        "test": records[n - n_test :] if n_test else [],
    }
    split_map = {
        k: syn_splits[k] + real_split_records[k] for k in ("train", "val", "test")
    }
    for s_rows in split_map.values():
        rng.shuffle(s_rows)
    all_records = records + real_records

    def _write_csv(path: Path, rows: list[tuple[str, str, bool]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "plate_text"])
            for rel_p, txt, _ in rows:
                writer.writerow([rel_p, txt])

    _write_csv(out / "annotations.csv", all_records)
    for split_name, rows in split_map.items():
        _write_csv(out / f"{split_name}_annotations.csv", rows)

    plate_cfg = {
        "max_plate_slots": 10,
        "alphabet": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_",
        "pad_char": "_",
        "img_height": 70,
        "img_width": 140,
        "keep_aspect_ratio": False,
        "image_color_mode": "rgb",
    }
    (out / "plate_config.yaml").write_text(
        yaml.safe_dump(plate_cfg, sort_keys=False), encoding="utf-8"
    )

    split_breakdown = {
        k: {
            "synthetic": len(syn_splits[k]),
            "real": len(real_split_records[k]),
            "total": len(split_map[k]),
        }
        for k in ("train", "val", "test")
    }
    summary = {
        "total_images": len(all_records),
        "synthetic_count": num_samples,
        "real_count": real_cnt,
        "one_line_count": one_line_cnt,
        "two_line_count": two_line_cnt,
        "splits": {k: len(v) for k, v in split_map.items()},
        "split_breakdown": split_breakdown,
        **real_stats,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic 1-line & 2-line Indian HSRP plates and merge filtered real crops."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/indian_plates_ocr"))
    parser.add_argument("--num-samples", type=int, default=15000)
    parser.add_argument("--two-line-ratio", type=float, default=0.45)
    parser.add_argument("--real-csv", type=Path, default=None, help="CSV with image_path,plate_text")
    parser.add_argument("--real-dir", type=Path, default=None, help="Folder of real crops named <PLATE>_*.jpg")
    parser.add_argument(
        "--real-voc-dir",
        action="extend",
        nargs="+",
        default=[],
        type=Path,
        help="One or more Pascal VOC dirs where XML <name>/<plate> holds plate text and <bndbox> crops it",
    )
    parser.add_argument("--real-upsample", type=int, default=3, help="Train-only upsample factor for real crops")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = generate_indian_plates_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        two_line_ratio=args.two_line_ratio,
        real_csv=args.real_csv,
        real_dir=args.real_dir,
        real_voc_dirs=args.real_voc_dir,
        real_upsample=args.real_upsample,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
