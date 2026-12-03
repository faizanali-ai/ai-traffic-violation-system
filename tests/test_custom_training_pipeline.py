"""Tests for Phase 2 custom training scripts and ready-to-swap 4-class + ONNX OCR backends."""

import ast
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml


def _make_dummy_jpg(path: Path, w: int = 320, h: int = 320, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = rng.integers(50, 200, (h, w, 3), dtype=np.uint8)
    # Add deterministic geometric structure so dHash differs per seed and Laplacian variance > 25
    cv2.rectangle(img, (10 + (seed * 7) % 80, 10), (min(w - 5, 120 + (seed * 11) % 80), h // 2), (240, 240, 240), 2)
    cv2.putText(img, f"S{seed}", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.imwrite(str(path), img)


def test_fetch_quality_datasets_with_mocked_kagglehub(tmp_path: Path, monkeypatch):
    from scripts.fetch_quality_datasets import CURATED_SOURCES, fetch_quality_datasets

    assert CURATED_SOURCES["helmet_voc"]["slug"] == "andrewmvd/helmet-detection"
    assert CURATED_SOURCES["smart_helmet_yolo"]["slug"] == "anushkagovindkadam/smart-helmet-detection-using-dl"
    assert CURATED_SOURCES["indian_helmet_yolo"]["slug"] == "aryanvaid13/indian-helmet-detection-dataset"

    dl_root = tmp_path / "kh_cache"

    def _fake_download(slug: str) -> str:
        if slug == CURATED_SOURCES["car_plate_voc"]["slug"]:
            raise RuntimeError("401 Unauthorized: simulated network/auth error")
        d = dl_root / slug.replace("/", "_")
        (d / "images").mkdir(parents=True, exist_ok=True)
        (d / "labels").mkdir(parents=True, exist_ok=True)
        _make_dummy_jpg(d / "images" / "sample_1.jpg", seed=1)
        if "indian-vehicle" in slug:
            (d / "sample_1.xml").write_text("<annotation></annotation>", encoding="utf-8")
        else:
            (d / "labels" / "sample_1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        return str(d)

    out_dir = tmp_path / "raw_datasets"
    unlabeled_src = tmp_path / "unlabeled_src"
    _make_dummy_jpg(unlabeled_src / "raw_web_1.jpg", seed=99)

    manifest = fetch_quality_datasets(
        sources=["rider_helmet_plate", "indian_vehicle_voc", "car_plate_voc"],
        output_dir=out_dir,
        unlabeled_dirs=[unlabeled_src],
        download_fn=_fake_download,
    )

    assert (out_dir / "manifest.json").is_file()
    saved_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert saved_manifest["sources"]["rider_helmet_plate"]["status"] == "downloaded"
    assert saved_manifest["sources"]["rider_helmet_plate"]["image_count"] == 1
    assert saved_manifest["sources"]["rider_helmet_plate"]["format"] == "YOLO"
    assert saved_manifest["sources"]["indian_vehicle_voc"]["format"] == "VOC"
    assert saved_manifest["sources"]["car_plate_voc"]["status"] == "failed"
    assert "401" in saved_manifest["sources"]["car_plate_voc"]["error"]
    # Unlabeled files go strictly to to_label/ without any .txt labels
    assert (out_dir / "to_label" / "raw_web_1.jpg").is_file()
    assert not list((out_dir / "to_label").glob("*.txt"))
    _ = manifest


def test_prepare_custom_datasets_merges_yolo_voc_negatives_and_prevents_leakage(tmp_path: Path):
    from scripts.prepare_custom_datasets import CANONICAL_CLASSES, prepare_custom_datasets

    # Source 1: YOLO dataset with heterogeneous class names, video-prefixed frames, and a bad box
    yolo_src = tmp_path / "raw_yolo"
    (yolo_src / "images").mkdir(parents=True)
    (yolo_src / "labels").mkdir(parents=True)
    (yolo_src / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "With Helmet", 1: "head", 2: "number_plate", 3: "rider"}}),
        encoding="utf-8",
    )
    seed_ctr = 10
    for grp in ("cam1", "cam2", "cam3", "cam4", "cam5", "cam6"):
        for fidx in range(2):
            seed_ctr += 1
            stem = f"{grp}_frame_{fidx:03d}"
            _make_dummy_jpg(yolo_src / "images" / f"{stem}.jpg", w=320, h=320, seed=seed_ctr)
            (yolo_src / "labels" / f"{stem}.txt").write_text(
                "0 0.5 0.25 0.2 0.2\n1 0.5 0.35 0.15 0.15\n2 0.5 0.8 0.2 0.1\n3 0.5 0.5 0.6 0.8\n"
                "0 1.5 0.5 0.0 0.2\n"      # out-of-bounds/zero-width bad box
                "0 0.5 0.25 0.01 0.01\n"   # tiny <10x10px box
                "2 0.5 0.8 0.9 0.05\n"     # extreme aspect >12:1 box
                "0 0.5 0.25 0.2 0.2\n",    # duplicate IoU >= 0.85 box
                encoding="utf-8",
            )

    # Corrupt label/image + quality-gate rejections (tiny, blurry, black, dHash duplicate)
    (yolo_src / "images" / "bad_frame_001.jpg").write_bytes(b"not-an-image")
    (yolo_src / "labels" / "bad_frame_001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    _make_dummy_jpg(yolo_src / "images" / "tiny_img.jpg", w=120, h=120, seed=500)
    (yolo_src / "labels" / "tiny_img.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    blur_img = np.full((320, 320, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(yolo_src / "images" / "blur_img.jpg"), blur_img)
    (yolo_src / "labels" / "blur_img.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    black_img = np.zeros((320, 320, 3), dtype=np.uint8)
    cv2.imwrite(str(yolo_src / "images" / "black_img.jpg"), black_img)
    (yolo_src / "labels" / "black_img.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Near-duplicate of cam1_frame_000 (seed=11) -> caught by dHash dedup
    _make_dummy_jpg(yolo_src / "images" / "dup_dhash.jpg", w=320, h=320, seed=11)
    (yolo_src / "labels" / "dup_dhash.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Source 2: VOC XML dataset (same-folder XML+JPG layout)
    voc_src = tmp_path / "raw_voc"
    voc_src.mkdir(parents=True)
    for idx in range(4):
        stem = f"voc_clip_{idx}_frame_001"
        _make_dummy_jpg(voc_src / f"{stem}.jpg", w=320, h=320, seed=200 + idx)
        (voc_src / f"{stem}.xml").write_text(
            """<annotation>
  <size><width>320</width><height>320</height></size>
  <object><name>without helmet</name><bndbox><xmin>40</xmin><ymin>20</ymin><xmax>100</xmax><ymax>90</ymax></bndbox></object>
  <object><name>license_plate</name><bndbox><xmin>100</xmin><ymin>200</ymin><xmax>180</xmax><ymax>240</ymax></bndbox></object>
</annotation>""",
            encoding="utf-8",
        )

    # Stem collision across .jpg and .png
    _make_dummy_jpg(yolo_src / "images" / "dup_stem.jpg", w=320, h=320, seed=301)
    (yolo_src / "labels" / "dup_stem.txt").write_text("0 0.5 0.2 0.2 0.2\n", encoding="utf-8")
    png_img = np.random.default_rng(302).integers(40, 210, (320, 320, 3), dtype=np.uint8)
    cv2.rectangle(png_img, (20, 20), (220, 220), (250, 250, 250), 3)
    cv2.imwrite(str(voc_src / "dup_stem.png"), png_img)
    (voc_src / "dup_stem.xml").write_text(
        """<annotation>
  <size><width>320</width><height>320</height></size>
  <object><name>without helmet</name><bndbox><xmin>40</xmin><ymin>20</ymin><xmax>100</xmax><ymax>90</ymax></bndbox></object>
</annotation>""",
        encoding="utf-8",
    )

    neg_dir = tmp_path / "negatives"
    for idx in range(5):
        _make_dummy_jpg(neg_dir / f"empty_road_{idx}.jpg", w=320, h=320, seed=400 + idx)

    # Unlabeled traffic video -> must go to to_label/ (NOT training negatives)
    unlabeled_vids = tmp_path / "unlabeled_vids"
    unlabeled_vids.mkdir()
    vw = cv2.VideoWriter(str(unlabeled_vids / "traffic.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 320))
    for i in range(4):
        frm = np.random.default_rng(700 + i).integers(40, 210, (320, 320, 3), dtype=np.uint8)
        vw.write(frm)
    vw.release()

    # Verified empty-road negative video -> becomes hard negative frames
    neg_vids = tmp_path / "neg_vids"
    neg_vids.mkdir()
    nvw = cv2.VideoWriter(str(neg_vids / "empty_road_cam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 320))
    for i in range(2):
        frm = np.random.default_rng(800 + i).integers(40, 210, (320, 320, 3), dtype=np.uint8)
        cv2.line(frm, (0, 160 + i * 20), (320, 160 + i * 20), (240, 240, 240), 3)
        nvw.write(frm)
    nvw.release()

    out_dir = tmp_path / "merged_dataset"
    report = prepare_custom_datasets(
        yolo_dirs=[yolo_src],
        voc_dirs=[voc_src],
        negatives_dir=neg_dir,
        videos_dir=unlabeled_vids,
        negative_videos_dir=neg_vids,
        output_dir=out_dir,
        negative_ratio=0.20,
        emit_rider_rois=True,
        seed=42,
    )

    assert (out_dir / "data.yaml").is_file()
    data_cfg = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_cfg["nc"] == 4
    assert [data_cfg["names"][i] for i in range(4)] == CANONICAL_CLASSES
    assert report["dropped_bad_boxes"] >= 12
    assert report["dropped_tiny_boxes"] >= 12
    assert report["dropped_extreme_aspect_boxes"] >= 12
    assert report["dropped_duplicate_boxes"] >= 12
    assert report["dropped_corrupt_images"] == 1
    assert report["dropped_tiny_images"] >= 1
    assert report["dropped_blurry_images"] >= 1
    assert report["dropped_exposure_images"] >= 1
    assert report["dropped_dhash_duplicates"] >= 1
    assert report["negatives_included"] >= 1
    assert report["train_rider_rois_emitted"] >= 1
    assert report["warnings"]  # < 100 test images triggers sanity warning
    assert list((out_dir / "to_label").glob("*.jpg"))
    assert not list((out_dir / "to_label").glob("*.txt"))

    # Zoomed rider ROIs must only be in train split, never in valid or test
    assert list((out_dir / "train" / "images").glob("*_roi_*"))
    assert not list((out_dir / "valid" / "images").glob("*_roi_*"))
    assert not list((out_dir / "test" / "images").glob("*_roi_*"))

    # Both dup_stem.jpg and dup_stem.png must preserve distinct label files
    all_lbl_files = list((out_dir).glob("*/labels/dup_stem*.txt"))
    assert len(all_lbl_files) == 2

    # Verify zero group leakage across splits (cam1_frame_000 & cam1_frame_001 in same split)
    split_groups: dict[str, set[str]] = {}
    for split in ("train", "valid", "test"):
        stems = [p.stem for p in (out_dir / split / "images").glob("*.jpg") if "_roi_" not in p.stem]
        assert len(stems) > 0
        groups = {s.split("_frame_")[0] for s in stems}
        split_groups[split] = groups
    assert split_groups["train"].isdisjoint(split_groups["valid"])
    assert split_groups["train"].isdisjoint(split_groups["test"])
    assert split_groups["valid"].isdisjoint(split_groups["test"])


def test_generate_indian_plates_produces_1line_2line_csv_and_merges_real(tmp_path: Path):
    from scripts.generate_indian_plates import generate_indian_plates_dataset

    real_dir = tmp_path / "real_plates"
    csv_lines = ["image_path,plate_text"]
    for idx in range(10):
        rp = real_dir / f"real_{idx:02d}.jpg"
        _make_dummy_jpg(rp, w=120, h=40, seed=900 + idx)
        csv_lines.append(f"{rp},mh-12 ab {1000 + idx}")
    # Tiny/blurry/short/invalid real crops that must be filtered out
    _make_dummy_jpg(real_dir / "too_short.jpg", w=120, h=40, seed=949)
    csv_lines.append(f"{real_dir / 'too_short.jpg'},AB12")
    _make_dummy_jpg(real_dir / "too_small.jpg", w=20, h=10, seed=950)
    csv_lines.append(f"{real_dir / 'too_small.jpg'},MH12AB9999")
    blur_plate = np.full((40, 120, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(real_dir / "too_blurry.jpg"), blur_plate)
    csv_lines.append(f"{real_dir / 'too_blurry.jpg'},MH12AB8888")

    real_csv = real_dir / "real.csv"
    real_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    # Also test --real-voc-dir extraction (matching saisirishan/indian-vehicle-dataset VOC XMLs)
    real_voc = tmp_path / "real_voc"
    real_voc.mkdir()
    for idx in range(5):
        vimg = real_voc / f"voc_plate_{idx}.jpg"
        _make_dummy_jpg(vimg, w=320, h=240, seed=960 + idx)
        (real_voc / f"voc_plate_{idx}.xml").write_text(
            f"""<annotation>
  <filename>voc_plate_{idx}.jpg</filename>
  <object><name>TS09CD{2000 + idx}</name><bndbox><xmin>40</xmin><ymin>80</ymin><xmax>200</xmax><ymax>140</ymax></bndbox></object>
  <object><name>INVALID</name><bndbox><xmin>40</xmin><ymin>80</ymin><xmax>200</xmax><ymax>140</ymax></bndbox></object>
</annotation>""",
            encoding="utf-8",
        )

    # Also test SQLite DB verified-plate extraction
    from app.db.database import (
        create_db_engine,
        create_violation_with_evidence,
        get_session,
        init_db,
        submit_verification,
    )

    db_path = tmp_path / "plates_test.db"
    db_engine = create_db_engine(f"sqlite:///{db_path}")
    init_db(db_engine)
    db_crop = real_dir / "db_verified_plate.jpg"
    _make_dummy_jpg(db_crop, w=130, h=45, seed=975)
    with get_session(db_engine) as s:
        v = create_violation_with_evidence(
            s,
            vehicle_id="BIKE_DB1",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="Not Recognized",
            ocr_confidence=0.0,
            confidence_score=0.9,
            camera_id="CAM_01",
            image_path="",
            number_plate_crop=str(db_crop),
        )
        submit_verification(
            s,
            event_id=v.event_id,
            reviewer_status="Approved",
            corrected_plate="KA01XY9876",
        )

    out_dir = tmp_path / "plates_out"
    summary = generate_indian_plates_dataset(
        output_dir=out_dir,
        num_samples=12,
        two_line_ratio=0.5,
        real_csv=real_csv,
        real_voc_dirs=[real_voc],
        sqlite_db=db_path,
        real_upsample=3,
        seed=7,
    )
    assert summary["synthetic_count"] == 12
    assert summary["real_count"] == 16
    assert summary["real_dropped_small"] >= 1
    assert summary["real_dropped_blur"] >= 1
    assert summary["real_dropped_invalid_text"] >= 1
    assert summary["two_line_count"] >= 1
    assert summary["one_line_count"] >= 1
    assert summary["split_breakdown"]["train"]["real"] > 0
    assert summary["split_breakdown"]["val"]["real"] > 0
    assert summary["split_breakdown"]["test"]["real"] > 0
    assert (out_dir / "annotations.csv").is_file()

    # Verify real-plate upsampling happens ONLY in train (zero leakage into val/test)
    split_real_ids: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        with (out_dir / f"{split}_annotations.csv").open("r", encoding="utf-8") as f:
            s_rows = list(csv.DictReader(f))
        split_real_ids[split] = {
            "_".join(Path(r["image_path"]).stem.split("_")[:2])
            for r in s_rows
            if Path(r["image_path"]).name.startswith("real_")
        }
        if split in ("val", "test"):
            real_paths = [r["image_path"] for r in s_rows if Path(r["image_path"]).name.startswith("real_")]
            assert len(real_paths) == len(split_real_ids[split])
    assert split_real_ids["train"].isdisjoint(split_real_ids["val"])
    assert split_real_ids["train"].isdisjoint(split_real_ids["test"])
    assert split_real_ids["val"].isdisjoint(split_real_ids["test"])

    with (out_dir / "annotations.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert any(r["plate_text"] == "MH12AB1000" for r in rows)
    for row in rows:
        img_p = out_dir / row["image_path"]
        assert img_p.is_file()
        assert 4 <= len(row["plate_text"]) <= 10


def test_custom_onnx_ocr_backend_and_single_4class_detector_interface(
    tmp_path: Path, monkeypatch
):
    import app.config as cfg_mod
    import app.vision.evidence as ev_mod
    import app.vision.processor as proc_mod
    from app.db.database import create_db_engine, init_db
    from app.vision.anpr import recognize_plate
    from app.vision.models_loader import CustomPlateOCRReader
    from app.vision.processor import process_single_image

    # 1. Verify config exports ready-to-swap custom paths
    assert hasattr(cfg_mod, "CUSTOM_VIOLATION_MODEL_PATH")
    assert hasattr(cfg_mod, "CUSTOM_OCR_ONNX_PATH")
    assert hasattr(cfg_mod, "CUSTOM_OCR_CONFIG_PATH")

    # 2. Mock ONNX Runtime session for fast-plate-ocr CCT (max_plate_slots=10, len(alphabet)=37)
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
    cfg_yaml = tmp_path / "plate_config.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "max_plate_slots": 10,
                "alphabet": alphabet,
                "pad_char": "_",
                "img_height": 70,
                "img_width": 140,
                "image_color_mode": "rgb",
            }
        ),
        encoding="utf-8",
    )
    onnx_dummy = tmp_path / "custom_indian_plate_ocr.onnx"
    onnx_dummy.write_bytes(b"mock-onnx")

    class _FakeInput:
        name = "input"
        shape = [1, 70, 140, 3]
        type = "tensor(uint8)"

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _outputs, feed):
            arr = feed["input"]
            assert arr.shape == (1, 70, 140, 3)
            logits = np.full((1, 10, len(alphabet)), 0.001, dtype=np.float32)
            for idx, ch in enumerate("MH12AB1234"):
                logits[0, idx, alphabet.index(ch)] = 0.96
            return [logits]

    reader = CustomPlateOCRReader(onnx_dummy, cfg_yaml, session=_FakeSession())
    crop = np.full((90, 180, 3), 220, dtype=np.uint8)
    res = recognize_plate(crop, plate_boxes=[[0, 0, 180, 90]], ocr_reader=reader)
    assert res["plate_text"] == "MH12AB1234"
    assert res["ocr_confidence"] >= 0.9

    # 3. Verify single 4-class detector works with verify_model=None
    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(proc_mod, "PLATE_RECOGNIZER_API_KEY", "")
    for d in ("evidence", "clips", "plates", "videos"):
        (tmp_path / d).mkdir()

    img_path = tmp_path / "custom4.jpg"
    _make_dummy_jpg(img_path, w=640, h=400)

    class _Boxes:
        def __init__(self, xyxy, cls_ids, confs):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)
            self.id = None

        def __len__(self):
            return len(self.xyxy)

    class _CocoStub:
        def __call__(self, _frame, **_kw):
            return [type("R", (), {"boxes": None})()]

    class _Custom4ClassStub:
        names = {0: "helmet", 1: "no_helmet", 2: "license_plate", 3: "motorcyclist"}

        def __call__(self, _frame, **_kw):
            # Tiny head (30x30=900) and plate (50x20=1000) inside large motorcyclist (240x280=67200)
            # -> raw box_iou is ~0.013 (< 0.05), but box_ioa is 1.0 (>= 0.50)
            boxes = _Boxes(
                [
                    [80, 60, 320, 340],    # motorcyclist
                    [150, 95, 180, 125],   # tiny no_helmet
                    [150, 250, 200, 270],  # tiny license_plate
                ],
                [3, 1, 2],
                [0.92, 0.89, 0.91],
            )
            return [type("R", (), {"boxes": boxes})()]

    monkeypatch.setattr(proc_mod, "get_coco_image_model", lambda: _CocoStub())
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: _Custom4ClassStub())
    monkeypatch.setattr(proc_mod, "get_ocr_reader", lambda: reader)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'c4.db'}")
    init_db(engine)
    img_res = process_single_image(img_path, camera_id="CAM_C4", engine=engine, save_to_db=True)
    assert len(img_res["violations"]) == 1
    assert img_res["violations"][0]["violation_type"] == "No Helmet"
    assert img_res["violations"][0]["registration_number"] == "MH12AB1234"

    # 4. Also verify process_video works with single 4-class detector (verify_model=None) + CustomPlateOCRReader
    from app.vision.processor import process_video

    vid_path = tmp_path / "videos" / "c4_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 400))
    for _ in range(5):
        writer.write(np.full((400, 640, 3), 120, dtype=np.uint8))
    writer.release()

    class _CocoVidStub:
        predictor = None

        def track(self, _frame, **_kw):
            boxes = torch.tensor([[100, 140, 260, 310], [130, 75, 210, 250]], dtype=torch.float32)
            cls_ids = torch.tensor([3, 0], dtype=torch.float32)
            confs = torch.tensor([0.92, 0.90], dtype=torch.float32)
            tids = torch.tensor([1, 10], dtype=torch.float32)
            b_obj = type("B", (), {"xyxy": boxes, "cls": cls_ids, "conf": confs, "id": tids, "__len__": lambda s: 2})()
            return [type("R", (), {"boxes": b_obj})()]

    class _Custom4BatchStub:
        names = {0: "helmet", 1: "no_helmet", 2: "license_plate", 3: "motorcyclist"}

        def __call__(self, crops, **_kw):
            boxes = _Boxes([[45, 25, 95, 75], [45, 165, 115, 200]], [1, 2], [0.90, 0.91])
            return [type("R", (), {"boxes": boxes})() for _ in crops]

    monkeypatch.setattr(proc_mod, "get_coco_model", lambda: _CocoVidStub())
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: _Custom4BatchStub())
    monkeypatch.setattr(proc_mod, "reset_coco_tracker", lambda *_a, **_k: None)

    vid_res = process_video(video_path=vid_path, camera_id="CAM_C4V", engine=engine)
    assert vid_res["total_violations"] == 1
    assert vid_res["plates_recognized"] == 1


def test_aliases_min_edge_and_plate_only_motorcycle_exclusion(tmp_path: Path):
    from scripts.prepare_custom_datasets import map_label_to_canonical_id, prepare_custom_datasets

    # 1. Verify driver/passenger helmet & bike aliases, and ignore ambiguous driver/passenger
    assert map_label_to_canonical_id("Driver with Helmet") == 0
    assert map_label_to_canonical_id("passenger_with_helmet") == 0
    assert map_label_to_canonical_id("Driver without Helmet") == 1
    assert map_label_to_canonical_id("passenger-without-helmet") == 1
    assert map_label_to_canonical_id("headlight") is None
    assert map_label_to_canonical_id("Bike") == 3
    assert map_label_to_canonical_id("motorbike") == 3
    assert map_label_to_canonical_id("Driver") is None
    assert map_label_to_canonical_id("Passenger") is None

    # 2. min_image_edge=128 keeps 150x150 images while rejecting 90x90 thumbnails
    yolo_src = tmp_path / "helmet_src"
    (yolo_src / "images").mkdir(parents=True)
    (yolo_src / "labels").mkdir(parents=True)
    (yolo_src / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "Driver with Helmet", 1: "Driver without Helmet", 2: "Bike", 3: "Driver"}}),
        encoding="utf-8",
    )
    for idx in range(4):
        stem = f"h_{idx}"
        _make_dummy_jpg(yolo_src / "images" / f"{stem}.jpg", w=150, h=150, seed=10 + idx)
        (yolo_src / "labels" / f"{stem}.txt").write_text(
            "0 0.5 0.25 0.25 0.25\n1 0.5 0.45 0.25 0.25\n2 0.5 0.6 0.6 0.7\n3 0.5 0.5 0.3 0.4\n",
            encoding="utf-8",
        )
    _make_dummy_jpg(yolo_src / "images" / "thumb.jpg", w=90, h=90, seed=99)
    (yolo_src / "labels" / "thumb.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    # 3. Plate-only source: 5 images, 2 contain motorcycles (flagged by stubbed detector), cap=2
    plate_src = tmp_path / "plate_only_src"
    (plate_src / "images").mkdir(parents=True)
    (plate_src / "labels").mkdir(parents=True)
    for idx in range(5):
        stem = f"car_or_bike_{idx}"
        _make_dummy_jpg(plate_src / "images" / f"{stem}.jpg", w=320, h=240, seed=200 + idx)
        (plate_src / "labels" / f"{stem}.txt").write_text("0 0.5 0.7 0.3 0.15\n", encoding="utf-8")

    class _StubBoxes:
        def __init__(self, has_moto: bool):
            self.cls = torch.tensor([3.0 if has_moto else 2.0])

        def __len__(self):
            return 1

    class _StubMotoModel:
        def __init__(self):
            self.calls = 0

        def __call__(self, img, **_kw):
            # Images with index 0 and 1 (detected via call order or pixel intensity? let's inspect path-free)
            self.calls += 1
            # Mark first 2 plate-only images as containing a motorcycle
            has_moto = self.calls <= 2
            return [type("R", (), {"boxes": _StubBoxes(has_moto)})()]

    out_dir = tmp_path / "out_balanced"
    report = prepare_custom_datasets(
        yolo_dirs=[yolo_src],
        plate_only_yolo_dirs=[plate_src],
        output_dir=out_dir,
        min_image_edge=128,
        max_plate_only_images=2,
        exclude_motorcycles_in_plate_only=True,
        motorcycle_detector=_StubMotoModel(),
        seed=42,
    )

    assert report["dropped_tiny_images"] == 1  # only thumb.jpg (90x90); 150x150 kept!
    assert report["dropped_plate_only_with_motorcycle"] == 2
    assert report["plate_only_kept"] == 2  # 5 - 2 moto = 3 clean, capped at max_plate_only_images=2
    assert report["dropped_plate_only_capped"] == 1
    assert "per_source_counts" in report
    assert "class_balance_ratio" in report
    # Driver class (id 3 in source) must have been dropped as unmapped, not forced to no_helmet/moto
    assert report["dropped_unmapped_classes"] == 4


def test_colab_notebooks_mount_drive_and_persist_outputs():
    repo_root = Path(__file__).resolve().parents[1]
    specs = [
        (
            repo_root / "notebooks" / "train_custom_yolo26s.ipynb",
            "custom_dataset.zip",
            ("custom_violation_yolo26s.pt", "custom_violation_yolo26s.onnx"),
        ),
        (
            repo_root / "notebooks" / "train_custom_plate_ocr.ipynb",
            "indian_plates_ocr.zip",
            ("custom_indian_plate_ocr.onnx", "plate_config.yaml"),
        ),
    ]

    for nb_path, zip_name, expected_outputs in specs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert code_cells

        combined_code = "\n".join("".join(c["source"]) for c in code_cells)
        assert 'drive.mount("/content/drive"' in combined_code
        assert "/content/drive/MyDrive/traffic_training" in combined_code
        assert zip_name in combined_code
        assert "outputs" in combined_code
        assert "files.upload()" not in combined_code
        for artifact in expected_outputs:
            assert artifact in combined_code

        # Strip Colab shell magic lines (!...) and confirm every Python cell parses cleanly
        for cell in code_cells:
            py_lines = [line for line in cell["source"] if not line.lstrip().startswith("!")]
            ast.parse("".join(py_lines))

    ocr_nb = json.loads((repo_root / "notebooks" / "train_custom_plate_ocr.ipynb").read_text(encoding="utf-8"))
    ocr_code = "\n".join("".join(c["source"]) for c in ocr_nb["cells"] if c.get("cell_type") == "code")
    for required in (
        "load_model_config_from_yaml",
        "fast_plate_ocr.train.model.model_schema",
        "rescaling",
        "tokenizer",
        "Conv2D",
        "BatchNormalization",
        "Activation",
        "MaxPooling2D",
        "patch_size",
        "positional_emb",
        "transformer_encoder",
        "stochastic_depth",
        "--mixed-precision-policy",
        "mixed_float16",
        '"120"',
        "runs_ocr",
        "stage1_scratch",
        "stage2_real_ft",
        "best.keras",
        "--save-dir",
        "Erfc",
        "Erf",
        "stage2_mix_annotations.csv",
        "0.0003",
        "real_exact",
    ):
        assert required in ocr_code, f"Missing {required!r} in train_custom_plate_ocr.ipynb"
    assert "tokenizer_params" not in ocr_code
    assert "transformer_params" not in ocr_code


def test_phase_b_legacy_models_and_easyocr_removed():
    import app.config as cfg
    import app.vision.models_loader as ml

    for removed_attr in (
        "CUSTOM_TRAFFIC_MODEL_PATH",
        "HELMET_VERIFY_MODEL_PATH",
        "PLATE_FALLBACK_MODEL_PATH",
    ):
        assert not hasattr(cfg, removed_attr), f"{removed_attr} should be removed from app.config"

    for removed_fn in ("get_helmet_verify_model", "get_plate_fallback_model"):
        assert not hasattr(ml, removed_fn), f"{removed_fn} should be removed from models_loader"

    models_dir = Path(__file__).resolve().parents[1] / "data" / "models"
    for legacy_file in ("traffic_helmet_plate.pt", "helmet_verify.pt", "plate_fallback.pt"):
        assert not (models_dir / legacy_file).exists(), f"{legacy_file} should be deleted"

    if cfg.CUSTOM_OCR_ONNX_PATH.is_file() and cfg.CUSTOM_OCR_CONFIG_PATH.is_file():
        reader = ml.get_ocr_reader()
        assert isinstance(reader, ml.CustomPlateOCRReader)


def test_config_defaults_step3():
    import app.config as cfg

    assert not hasattr(cfg, "TRAIN2_METRICS_DIR")
    assert cfg.DATASET_DIR == cfg.DATA_DIR / "custom_dataset"
    assert cfg.BENCHMARK_TEST_DIR == cfg.DATA_DIR / "custom_dataset" / "test"
    assert cfg.CONFIDENCE_THRESHOLD == 0.35
    assert cfg.CUSTOM_VIOLATION_MODEL_PATH == cfg.MODELS_DIR / "custom_violation_yolo26s.onnx"
    assert cfg.TARGET_ANALYSIS_FPS == 10.0
    assert cfg.MAX_FRAME_EDGE == 1280
    assert cfg.RETENTION_DAYS == 30
    assert cfg.CAMERA_ID == "CAM_01"
    assert cfg.CAMERA_LOCATION == "Main_Junction"
