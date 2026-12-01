"""Download curated, labeled Indian traffic datasets into data/raw_datasets/."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path

_LOGGER = logging.getLogger(__name__)
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CURATED_SOURCES: dict[str, dict[str, str]] = {
    "rider_helmet_plate": {
        "slug": "aneesarom/rider-with-helmet-without-helmet-number-plate",
        "description": "4-class: rider, with helmet, without helmet, number plate",
    },
    "indian_vehicle_voc": {
        "slug": "saisirishan/indian-vehicle-dataset",
        "description": "Indian vehicle plates with Pascal VOC XML bboxes + plate text",
    },
    "indian_plates_labels": {
        "slug": "kedarsai/indian-license-plates-with-labels",
        "description": "Indian license plate bboxes",
    },
    "car_plate_voc": {
        "slug": "andrewmvd/car-plate-detection",
        "description": "Pascal VOC car plate detection bboxes",
    },
    "helmet_voc": {
        "slug": "andrewmvd/helmet-detection",
        "description": "764 VOC images: With helmet / Without helmet",
    },
    "smart_helmet_yolo": {
        "slug": "anushkagovindkadam/smart-helmet-detection-using-dl",
        "description": "YOLO: Driver/Passenger with/without Helmet, Bike",
    },
    "indian_helmet_yolo": {
        "slug": "aryanvaid13/indian-helmet-detection-dataset",
        "description": "Indian helmet detection dataset",
    },
}


def _detect_format_and_counts(root: Path) -> tuple[int, str]:
    img_count = 0
    has_yolo = False
    has_voc = False
    has_csv = False
    ignored_txt = {"classes.txt", "readme.txt", "notes.txt", "license.txt"}

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in _IMAGE_SUFFIXES:
            img_count += 1
        elif suf == ".xml":
            has_voc = True
        elif suf == ".csv":
            has_csv = True
        elif suf == ".txt" and p.name.lower() not in ignored_txt:
            has_yolo = True

    parts = []
    if has_yolo:
        parts.append("YOLO")
    if has_voc:
        parts.append("VOC")
    if has_csv:
        parts.append("CSV")
    fmt = "+".join(parts) if parts else "unlabeled"
    return img_count, fmt


def _kagglehub_download(slug: str) -> str:
    import kagglehub

    return str(kagglehub.dataset_download(slug))


def fetch_quality_datasets(
    *,
    sources: list[str] | None = None,
    output_dir: Path = Path("data/raw_datasets"),
    roboflow_zips: list[Path] | None = None,
    extra_dirs: list[Path] | None = None,
    unlabeled_dirs: list[Path] | None = None,
    download_fn: Callable[[str], str] | None = None,
) -> dict:
    """Download curated Kaggle datasets + ingest local zips/dirs into output_dir with manifest.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    downloader = download_fn or _kagglehub_download

    selected = list(CURATED_SOURCES.keys()) if (not sources or "all" in sources) else list(sources)
    manifest_sources: dict[str, dict] = {}

    for key in selected:
        if key not in CURATED_SOURCES:
            manifest_sources[key] = {
                "status": "skipped",
                "error": f"Unknown source '{key}'",
                "image_count": 0,
                "format": "unknown",
                "local_path": None,
            }
            continue
        meta = CURATED_SOURCES[key]
        dest_dir = out / key
        try:
            cached_path = Path(downloader(meta["slug"]))
            if not cached_path.exists():
                raise FileNotFoundError(f"Download path missing: {cached_path}")
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            shutil.copytree(cached_path, dest_dir)
            img_cnt, fmt = _detect_format_and_counts(dest_dir)
            manifest_sources[key] = {
                "slug": meta["slug"],
                "description": meta["description"],
                "status": "downloaded",
                "image_count": img_cnt,
                "format": fmt,
                "local_path": str(dest_dir),
            }
        except Exception as exc:  # noqa: BLE001 - network/auth/import errors must degrade gracefully
            _LOGGER.warning("Failed to download '%s' (%s): %s", key, meta["slug"], exc)
            manifest_sources[key] = {
                "slug": meta["slug"],
                "description": meta["description"],
                "status": "failed",
                "error": str(exc),
                "image_count": 0,
                "format": "none",
                "local_path": None,
            }

    for zpath in roboflow_zips or []:
        zp = Path(zpath)
        key = f"roboflow_{zp.stem}"
        dest_dir = out / key
        if not zp.is_file():
            manifest_sources[key] = {
                "status": "failed",
                "error": f"Zip not found: {zp}",
                "image_count": 0,
                "format": "none",
                "local_path": None,
            }
            continue
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "r") as zf:
            root_resolved = dest_dir.resolve()
            for member in zf.infolist():
                target = (dest_dir / member.filename).resolve()
                target.relative_to(root_resolved)
            zf.extractall(dest_dir)
        img_cnt, fmt = _detect_format_and_counts(dest_dir)
        manifest_sources[key] = {
            "status": "ingested",
            "image_count": img_cnt,
            "format": fmt,
            "local_path": str(dest_dir),
        }

    for edir in extra_dirs or []:
        ep = Path(edir)
        key = f"extra_{ep.name}"
        dest_dir = out / key
        if not ep.is_dir():
            manifest_sources[key] = {
                "status": "failed",
                "error": f"Directory not found: {ep}",
                "image_count": 0,
                "format": "none",
                "local_path": None,
            }
            continue
        if ep.resolve() != dest_dir.resolve():
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            shutil.copytree(ep, dest_dir)
        img_cnt, fmt = _detect_format_and_counts(dest_dir)
        manifest_sources[key] = {
            "status": "ingested",
            "image_count": img_cnt,
            "format": fmt,
            "local_path": str(dest_dir),
        }

    # Strictly isolate any unlabeled media in to_label/ — never emit empty .txt labels
    to_label_count = 0
    if unlabeled_dirs:
        to_label_dir = out / "to_label"
        to_label_dir.mkdir(parents=True, exist_ok=True)
        for udir in unlabeled_dirs:
            up = Path(udir)
            if not up.is_dir():
                continue
            for img_p in sorted(up.rglob("*")):
                if img_p.is_file() and img_p.suffix.lower() in _IMAGE_SUFFIXES:
                    dest = to_label_dir / img_p.name
                    if dest.exists():
                        dest = to_label_dir / f"{img_p.stem}_{to_label_count:05d}{img_p.suffix.lower()}"
                    shutil.copy2(img_p, dest)
                    to_label_count += 1

    manifest = {
        "output_dir": str(out),
        "sources": manifest_sources,
        "to_label_images": to_label_count,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Download curated, labeled Indian traffic & plate datasets into data/raw_datasets/."
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        choices=[*CURATED_SOURCES.keys(), "all"],
        help="Curated Kaggle dataset keys to fetch (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw_datasets"),
        help="Destination directory for downloaded datasets and manifest.json.",
    )
    parser.add_argument(
        "--roboflow-zip",
        action="append",
        default=[],
        type=Path,
        help="Optional local Roboflow YOLO/VOC zip archive to ingest.",
    )
    parser.add_argument(
        "--extra-dir",
        action="append",
        default=[],
        type=Path,
        help="Optional local labeled dataset directory to ingest.",
    )
    parser.add_argument(
        "--unlabeled-dir",
        action="append",
        default=[],
        type=Path,
        help="Optional unlabeled media dir staged strictly to to_label/ (never auto-labeled).",
    )
    args = parser.parse_args()

    manifest = fetch_quality_datasets(
        sources=args.sources,
        output_dir=args.output_dir,
        roboflow_zips=args.roboflow_zip,
        extra_dirs=args.extra_dir,
        unlabeled_dirs=args.unlabeled_dir,
    )
    print("=== Raw Dataset Harvest Manifest ===")
    for key, info in manifest["sources"].items():
        print(
            f"  - {key:22s} | status={info['status']:10s} | format={info['format']:9s} "
            f"| images={info['image_count']} | path={info.get('local_path')}"
        )
        if info.get("error"):
            print(f"      reason: {info['error']}")
    print(f"Manifest saved: {Path(args.output_dir) / 'manifest.json'}")


if __name__ == "__main__":
    main()
