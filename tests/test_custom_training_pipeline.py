"""Tests for Phase 2 custom training scripts and ready-to-swap 4-class + ONNX OCR backends."""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml


def _make_dummy_jpg(path: Path, w: int = 160, h: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((h, w, 3), 110, dtype=np.uint8)
    cv2.imwrite(str(path), img)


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
    for grp in ("cam1", "cam2", "cam3", "cam4", "cam5", "cam6"):
        for fidx in range(2):
            stem = f"{grp}_frame_{fidx:03d}"
            _make_dummy_jpg(yolo_src / "images" / f"{stem}.jpg")
            (yolo_src / "labels" / f"{stem}.txt").write_text(
                "0 0.5 0.2 0.2 0.2\n1 0.5 0.4 0.15 0.15\n2 0.5 0.8 0.2 0.1\n3 0.5 0.5 0.4 0.7\n"
                "0 1.5 0.5 0.0 0.2\n",  # invalid box -> must be dropped
                encoding="utf-8",
            )

    # Corrupt label/image check
    (yolo_src / "images" / "bad_frame_001.jpg").write_bytes(b"not-an-image")
    (yolo_src / "labels" / "bad_frame_001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # Source 2: VOC XML dataset
    voc_src = tmp_path / "raw_voc"
    (voc_src / "JPEGImages").mkdir(parents=True)
    (voc_src / "Annotations").mkdir(parents=True)
    for idx in range(4):
        stem = f"voc_clip_{idx}_frame_001"
        _make_dummy_jpg(voc_src / "JPEGImages" / f"{stem}.jpg", w=200, h=100)
        (voc_src / "Annotations" / f"{stem}.xml").write_text(
            """<annotation>
  <size><width>200</width><height>100</height></size>
  <object><name>without helmet</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>50</ymax></bndbox></object>
  <object><name>license_plate</name><bndbox><xmin>80</xmin><ymin>60</ymin><xmax>140</xmax><ymax>90</ymax></bndbox></object>
</annotation>""",
            encoding="utf-8",
        )

    # Hard negatives (empty road backgrounds) + stem collision across .jpg and .png
    _make_dummy_jpg(yolo_src / "images" / "dup_stem.jpg")
    (yolo_src / "labels" / "dup_stem.txt").write_text("0 0.5 0.2 0.2 0.2\n", encoding="utf-8")
    png_path = voc_src / "JPEGImages" / "dup_stem.png"
    cv2.imwrite(str(png_path), np.full((100, 200, 3), 110, dtype=np.uint8))
    (voc_src / "Annotations" / "dup_stem.xml").write_text(
        """<annotation>
  <size><width>200</width><height>100</height></size>
  <object><name>without helmet</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>50</ymax></bndbox></object>
</annotation>""",
        encoding="utf-8",
    )

    neg_dir = tmp_path / "negatives"
    for idx in range(5):
        _make_dummy_jpg(neg_dir / f"empty_road_{idx}.jpg")

    out_dir = tmp_path / "merged_dataset"
    report = prepare_custom_datasets(
        yolo_dirs=[yolo_src],
        voc_dirs=[voc_src],
        negatives_dir=neg_dir,
        output_dir=out_dir,
        negative_ratio=0.10,
        seed=42,
    )

    assert (out_dir / "data.yaml").is_file()
    data_cfg = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_cfg["nc"] == 4
    assert [data_cfg["names"][i] for i in range(4)] == CANONICAL_CLASSES
    assert report["dropped_bad_boxes"] >= 12
    assert report["dropped_corrupt_images"] == 1
    assert report["negatives_included"] >= 1

    # Both dup_stem.jpg and dup_stem.png must preserve distinct label files
    all_lbl_files = list((out_dir).glob("*/labels/dup_stem*.txt"))
    assert len(all_lbl_files) == 2

    # Verify zero group leakage across splits (cam1_frame_000 & cam1_frame_001 in same split)
    split_groups: dict[str, set[str]] = {}
    for split in ("train", "valid", "test"):
        stems = [p.stem for p in (out_dir / split / "images").glob("*.jpg")]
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
        _make_dummy_jpg(rp, w=120, h=40)
        csv_lines.append(f"{rp},mh-12 ab {1000 + idx}")
    real_csv = real_dir / "real.csv"
    real_csv.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "plates_out"
    summary = generate_indian_plates_dataset(
        output_dir=out_dir,
        num_samples=12,
        two_line_ratio=0.5,
        real_csv=real_csv,
        real_upsample=3,
        seed=7,
    )
    assert summary["synthetic_count"] == 12
    assert summary["real_count"] == 10
    assert summary["two_line_count"] >= 1
    assert summary["one_line_count"] >= 1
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
    monkeypatch.setattr(proc_mod, "get_helmet_verify_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_plate_fallback_model", lambda: None)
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
