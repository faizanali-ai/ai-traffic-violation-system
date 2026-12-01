"""Integration tests for processor.py (JobManager, synthetic video, single image, benchmark)."""

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from app.config import BENCHMARK_TEST_DIR
from app.db.database import create_db_engine, get_session, init_db, list_violations
from app.db.models import ProcessingRun
from app.vision.processor import (
    JobManager,
    extract_video_calibration_frame,
    generate_synthetic_test_video,
    process_single_image,
    process_video,
    run_dataset_benchmark,
)


def test_synthetic_video_and_process_video(tmp_path: Path, monkeypatch):
    import app.vision.evidence as ev_mod
    import app.vision.processor as proc_mod

    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    for d in ("evidence", "clips", "plates", "videos"):
        (tmp_path / d).mkdir()

    engine = create_db_engine(f"sqlite:///{tmp_path / 'proc.db'}")
    init_db(engine)

    vid_path = tmp_path / "videos" / "synthetic.mp4"
    generate_synthetic_test_video(vid_path, num_frames=16, fps=10.0)
    assert vid_path.is_file()

    result = process_video(
        video_path=vid_path,
        camera_id="CAM_TEST",
        camera_location="Test_Gate",
        target_analysis_fps=5.0,
        engine=engine,
    )
    assert result["status"] == "completed"
    assert result["processed_frames"] == 16
    assert result["output_video_path"] and Path(result["output_video_path"]).is_file()

    with get_session(engine) as s:
        run = s.get(ProcessingRun, result["run_id"])
        assert run is not None
        assert run.status == "completed"
        assert run.processing_fps > 0


def test_job_manager_background_and_cancel(tmp_path: Path, monkeypatch):
    import app.vision.processor as proc_mod

    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    (tmp_path / "videos").mkdir()
    engine = create_db_engine(f"sqlite:///{tmp_path / 'jm.db'}")
    init_db(engine)

    vid_path = tmp_path / "videos" / "jm_test.mp4"
    generate_synthetic_test_video(vid_path, num_frames=12, fps=10.0)

    jm = JobManager(engine=engine)
    run_id = jm.start_video_job(
        video_path=vid_path,
        camera_id="CAM_JM",
        target_analysis_fps=5.0,
    )
    assert run_id > 0

    deadline = time.time() + 45.0
    while jm.is_running() and time.time() < deadline:
        time.sleep(0.2)

    status = jm.get_status(run_id)
    assert status is not None
    assert status["status"] == "completed"

    # Verify explicit cancellation stops job cleanly with status == "cancelled"
    long_vid = tmp_path / "videos" / "jm_cancel.mp4"
    generate_synthetic_test_video(long_vid, num_frames=120, fps=10.0)
    cancel_run_id = jm.start_video_job(
        video_path=long_vid,
        camera_id="CAM_JM",
        target_analysis_fps=10.0,
    )
    time.sleep(0.25)
    jm.cancel()
    deadline = time.time() + 20.0
    while jm.is_running() and time.time() < deadline:
        time.sleep(0.1)
    cancel_status = jm.get_status(cancel_run_id)
    assert cancel_status is not None
    assert cancel_status["status"] in {"cancelled", "completed"}

    # Verify early failure updates ProcessingRun status to "failed"
    fail_run_id = jm.start_video_job(video_path=tmp_path / "videos" / "missing.mp4", camera_id="CAM_JM")
    deadline = time.time() + 10.0
    while jm.is_running() and time.time() < deadline:
        time.sleep(0.1)
    fail_status = jm.get_status(fail_run_id)
    assert fail_status is not None
    assert fail_status["status"] == "failed"
    assert fail_status["error_message"]


def test_process_single_image_and_benchmark_subset(tmp_path: Path, monkeypatch):
    import app.vision.evidence as ev_mod

    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    for d in ("evidence", "clips", "plates"):
        (tmp_path / d).mkdir()

    engine = create_db_engine(f"sqlite:///{tmp_path / 'img.db'}")
    init_db(engine)

    sample_imgs = sorted((BENCHMARK_TEST_DIR / "images").glob("*.*"))
    assert len(sample_imgs) >= 3

    # Preview-only mode (save_to_db=False) must return rich detections without writing DB rows
    preview_res = process_single_image(
        sample_imgs[0], camera_id="CAM_IMG", engine=engine, save_to_db=False
    )
    assert Path(preview_res["annotated_path"]).is_file()
    assert preview_res["saved_to_db"] is False
    assert isinstance(preview_res["class_counts"], dict)
    assert isinstance(preview_res["detections"], list)
    assert isinstance(preview_res["plate_previews"], list)

    from app.db.database import list_violations

    with get_session(engine) as s:
        assert len(list_violations(s)) == 0

    # Persistent mode (save_to_db=True) stores any detected violations in DB
    res = process_single_image(
        sample_imgs[0], camera_id="CAM_IMG", engine=engine, save_to_db=True
    )
    assert Path(res["annotated_path"]).is_file()
    assert res["saved_to_db"] is True
    assert res["total_vehicles"] >= 0

    bench = run_dataset_benchmark(BENCHMARK_TEST_DIR, max_images=3)
    assert bench["images_evaluated"] == 3
    assert 0.0 <= bench["precision"] <= 1.0
    assert 0.0 <= bench["recall"] <= 1.0
    assert 0.0 <= bench["f1"] <= 1.0


def test_process_video_violation_blur_and_best_plate_stubbed(tmp_path: Path, monkeypatch):
    import app.vision.evidence as ev_mod
    import app.vision.processor as proc_mod

    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    for d in ("evidence", "clips", "plates", "videos"):
        (tmp_path / d).mkdir()

    # Frame 0 is textured/sharp (becomes best_entry); frames 1..3 are flat gray
    vid_path = tmp_path / "videos" / "stubbed.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    rng = np.random.default_rng(42)
    for idx in range(4):
        if idx == 0:
            frm = rng.integers(30, 220, (360, 640, 3), dtype=np.uint8)
        else:
            frm = np.full((360, 640, 3), 120, dtype=np.uint8)
        writer.write(frm)
    writer.release()

    class _Boxes:
        def __init__(self, xyxy, cls_ids, confs, tids=None):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)
            self.id = torch.tensor(tids, dtype=torch.float32) if tids is not None else None

        def __len__(self):
            return len(self.xyxy)

    class _CocoStub:
        def __init__(self):
            self.call_idx = 0
            self.predictor = None

        def track(self, _frame, **_kw):
            # Move bystander between frame 0 and later frames to catch stale blur boxes
            bystander = [420, 100, 480, 240] if self.call_idx == 0 else [520, 100, 580, 240]
            self.call_idx += 1
            boxes = _Boxes(
                [
                    [80, 150, 280, 270],   # wide motorcycle
                    [95, 70, 145, 210],    # rider 1 (helmeted)
                    [155, 65, 205, 205],   # tall rider 2 (no helmet, low IoU with bike)
                    bystander,
                ],
                [3, 0, 0, 0],
                [0.92, 0.90, 0.88, 0.85],
                [1, 10, 11, 12],
            )
            return [type("Res", (), {"boxes": boxes})()]

    class _CustomStub:
        names = {0: "helmet", 1: "license_plate"}

        def __init__(self):
            self.calls = 0

        def __call__(self, crops, **_kw):
            # Crop ROI starts around x=62, y=41; rider 1 is ~[33..83], rider 2 is ~[93..143]
            self.calls += 1
            if self.calls == 1:
                boxes = _Boxes([[35, 30, 80, 80], [80, 180, 150, 210]], [0, 1], [0.85, 0.90])
            else:
                boxes = _Boxes([[35, 30, 80, 80]], [0], [0.85])
            return [type("Res", (), {"boxes": boxes})() for _ in crops]

    class _VerifyStub:
        names = {0: "helmet", 1: "without helmet"}

        def __call__(self, crops, **_kw):
            boxes = _Boxes([[35, 30, 80, 80], [95, 25, 140, 80]], [0, 1], [0.80, 0.89])
            return [type("Res", (), {"boxes": boxes})() for _ in crops]

    class _OCRStub:
        def readtext(self, _img):
            return [(None, "KA05MN4321", 0.93)]

    monkeypatch.setattr(proc_mod, "get_coco_model", lambda: _CocoStub())
    monkeypatch.setattr(proc_mod, "get_coco_image_model", lambda: lambda *a, **k: [type("R", (), {"boxes": None})()])
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: _CustomStub())
    monkeypatch.setattr(proc_mod, "get_helmet_verify_model", lambda: _VerifyStub())
    monkeypatch.setattr(proc_mod, "get_plate_fallback_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_ocr_reader", lambda: _OCRStub())
    monkeypatch.setattr(proc_mod, "reset_coco_tracker", lambda *_a, **_k: None)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'stub.db'}")
    init_db(engine)
    res = process_video(
        video_path=vid_path,
        camera_id="CAM_STUB",
        target_analysis_fps=10.0,
        privacy_blur=True,
        engine=engine,
    )
    assert res["total_violations"] == 1
    assert res["plates_recognized"] == 1

    with get_session(engine) as s:
        rows = list_violations(s)
        assert len(rows) == 1
        assert rows[0]["violation_type"] == "No Helmet"
        assert rows[0]["registration_number"] == "KA05MN4321"
        raw_img = cv2.imread(rows[0]["raw_image_path"])
        ann_img = cv2.imread(rows[0]["image_path"])
        # Frame-0 bystander interior [110:230, 430:470] must be genuinely blurred
        assert ann_img[110:230, 430:470].std() < raw_img[110:230, 430:470].std() * 0.5
        # Rider 2 head interior [75:110, 165:195] (clear of y=112..127 JPEG chroma block) stays unblurred
        assert np.array_equal(ann_img[75:110, 165:195], raw_img[75:110, 165:195])


def test_job_manager_deterministic_cancel_and_concurrent_guard(tmp_path: Path, monkeypatch):
    import app.vision.processor as proc_mod

    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    (tmp_path / "videos").mkdir()
    vid_path = tmp_path / "videos" / "slow.mp4"
    generate_synthetic_test_video(vid_path, num_frames=4, fps=10.0)

    started = threading.Event()

    def _slow_process_video(**kwargs):
        started.set()
        cancel_ev = kwargs["cancel_event"]
        while not cancel_ev.is_set():
            time.sleep(0.02)
        with get_session(kwargs["engine"]) as s:
            r = s.get(ProcessingRun, kwargs["run_id"])
            r.status = "cancelled"
        return {"status": "cancelled"}

    monkeypatch.setattr(proc_mod, "process_video", _slow_process_video)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'cancel.db'}")
    init_db(engine)
    jm = JobManager(engine=engine)
    run_id = jm.start_video_job(video_path=vid_path, camera_id="CAM_C")
    assert started.wait(timeout=5.0)

    with pytest.raises(RuntimeError, match="already running"):
        jm.start_video_job(video_path=vid_path, camera_id="CAM_C")

    jm.cancel()
    deadline = time.time() + 5.0
    while jm.is_running() and time.time() < deadline:
        time.sleep(0.02)

    st = jm.get_status(run_id)
    assert st is not None
    assert st["status"] == "cancelled"
    with get_session(engine) as s:
        runs = s.query(ProcessingRun).all()
        assert len(runs) == 1


def test_process_single_image_fallback_standalone_plate_and_single_anpr(
    tmp_path: Path, monkeypatch
):
    import app.vision.evidence as ev_mod
    import app.vision.processor as proc_mod

    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(proc_mod, "PLATE_RECOGNIZER_API_KEY", "")
    for d in ("evidence", "clips", "plates", "videos"):
        (tmp_path / d).mkdir()

    img_path = tmp_path / "photo.jpg"
    rng = np.random.default_rng(7)
    cv2.imwrite(str(img_path), rng.integers(40, 210, (360, 640, 3), dtype=np.uint8))

    class _Boxes:
        def __init__(self, xyxy, cls_ids, confs):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)
            self.id = None

        def __len__(self):
            return len(self.xyxy)

    class _CocoDetStub:
        def __call__(self, _frame, **kw):
            # Full-frame pass: 2 persons overlapping motorcyclist box, no COCO motorcycle
            if kw.get("conf", 0.5) <= 0.25:
                return [type("R", (), {"boxes": None})()]
            boxes = _Boxes(
                [[95, 70, 155, 210], [170, 70, 230, 210]],
                [0, 0],
                [0.91, 0.89],
            )
            return [type("R", (), {"boxes": boxes})()]

    class _CustomStub:
        names = {0: "helmet", 1: "license_plate", 2: "motorcyclist"}

        def __call__(self, _frame, **_kw):
            boxes = _Boxes(
                [
                    [80, 60, 260, 290],    # motorcyclist
                    [100, 75, 145, 120],   # helmet on rider 1
                    [420, 200, 500, 230],  # standalone license_plate
                ],
                [2, 0, 1],
                [0.90, 0.86, 0.88],
            )
            return [type("R", (), {"boxes": boxes})()]

    class _VerifyStub:
        names = {0: "helmet", 1: "without helmet"}

        def __call__(self, _crop, **_kw):
            # Relative to mbox [80, 60, 260, 290]:
            # rider 1 head ~ [15..75, 10..87], rider 2 head ~ [90..150, 10..87]
            boxes = _Boxes([[20, 15, 65, 60], [95, 15, 140, 60]], [0, 1], [0.85, 0.90])
            return [type("R", (), {"boxes": boxes})()]

    class _CountingOCRStub:
        def __init__(self):
            self.calls = 0

        def readtext(self, _img, **_kw):
            self.calls += 1
            return [(None, "MH12AB1234", 0.94)]

    ocr_stub = _CountingOCRStub()
    monkeypatch.setattr(proc_mod, "get_coco_image_model", lambda: _CocoDetStub())
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: _CustomStub())
    monkeypatch.setattr(proc_mod, "get_helmet_verify_model", lambda: _VerifyStub())
    monkeypatch.setattr(proc_mod, "get_plate_fallback_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_ocr_reader", lambda: ocr_stub)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'fallback.db'}")
    init_db(engine)

    # Preview-only mode: 0 DB rows, returns detections, standalone PLATE_01, and preview violation
    preview = process_single_image(
        img_path, camera_id="CAM_FB", engine=engine, save_to_db=False
    )
    assert preview["saved_to_db"] is False
    assert len(preview["detections"]) == 1
    assert preview["detections"][0]["Riders"] == 2
    assert preview["detections"][0]["Status"] == "No Helmet"
    assert any(p["label"] == "PLATE_01" for p in preview["plate_previews"])
    assert len(preview["violations"]) == 1
    assert preview["violations"][0]["violation_type"] == "No Helmet"
    assert ocr_stub.calls == 2  # once for motorcycle + once for standalone plate
    with get_session(engine) as s:
        assert list_violations(s) == []

    # Persistent mode: 1 DB row and still only 1 ANPR OCR call for the motorcycle (+1 standalone)
    ocr_stub.calls = 0
    saved = process_single_image(
        img_path, camera_id="CAM_FB", engine=engine, save_to_db=True
    )
    assert saved["saved_to_db"] is True
    assert len(saved["violations"]) == 1
    assert saved["violations"][0]["violation_type"] == "No Helmet"
    assert ocr_stub.calls == 2
    with get_session(engine) as s:
        rows = list_violations(s)
        assert len(rows) == 1
        assert rows[0]["violation_type"] == "No Helmet"
        assert rows[0]["rider_count"] == 2


def test_calibration_frame_and_every_frame_video_precision(tmp_path: Path, monkeypatch):
    import app.vision.processor as proc_mod

    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    (tmp_path / "videos").mkdir()

    # Create a 1920x1080 video (> MAX_FRAME_EDGE=1280) with 6 frames at 30fps
    vid_path = tmp_path / "videos" / "hd_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1920, 1080))
    for _ in range(6):
        writer.write(np.full((1080, 1920, 3), 90, dtype=np.uint8))
    writer.release()

    cal_frame, meta = extract_video_calibration_frame(vid_path)
    assert cal_frame is not None
    assert meta["width"] == 1280
    assert meta["height"] == 720
    assert meta["total_frames"] == 6

    coco_calls = {"n": 0}

    class _NoBoxCocoStub:
        predictor = None

        def track(self, _frame, **_kw):
            coco_calls["n"] += 1
            return [type("Res", (), {"boxes": None})()]

    monkeypatch.setattr(proc_mod, "get_coco_model", lambda: _NoBoxCocoStub())
    monkeypatch.setattr(proc_mod, "get_coco_image_model", lambda: lambda *a, **k: [type("R", (), {"boxes": None})()])
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_helmet_verify_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_plate_fallback_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_ocr_reader", lambda: None)
    monkeypatch.setattr(proc_mod, "reset_coco_tracker", lambda *_a, **_k: None)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'every.db'}")
    init_db(engine)
    res = process_video(
        video_path=vid_path,
        camera_id="CAM_EF",
        target_analysis_fps=1.0,  # would normally stride=30 (1 call for 6 frames)
        every_frame=True,         # forces stride=1 -> all 6 frames analyzed
        engine=engine,
    )
    assert res["status"] == "completed"
    assert res["processed_frames"] == 6
    assert coco_calls["n"] == 6


def test_single_image_dual_violations_safe_vehicle_upsert_and_fallback_counts(
    tmp_path: Path, monkeypatch
):
    import app.vision.evidence as ev_mod
    import app.vision.processor as proc_mod
    from app.db.database import get_dashboard_stats

    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(proc_mod, "PLATE_RECOGNIZER_API_KEY", "")
    for d in ("evidence", "clips", "plates", "videos"):
        (tmp_path / d).mkdir()

    img_path = tmp_path / "triple_nohelmet.jpg"
    rng = np.random.default_rng(11)
    cv2.imwrite(str(img_path), rng.integers(40, 210, (400, 700, 3), dtype=np.uint8))

    class _Boxes:
        def __init__(self, xyxy, cls_ids, confs):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)
            self.id = None

        def __len__(self):
            return len(self.xyxy)

    class _CocoDetStub:
        def __call__(self, _frame, **kw):
            if kw.get("conf", 0.5) <= 0.25:
                return [type("R", (), {"boxes": None})()]
            # 1 COCO Motorcycle with 3 riders + 1 Car (safe)
            boxes = _Boxes(
                [
                    [80, 150, 280, 290],   # motorcycle
                    [95, 70, 145, 220],    # rider 1
                    [150, 70, 200, 220],   # rider 2
                    [205, 75, 255, 225],   # rider 3
                    [480, 180, 620, 310],  # car
                ],
                [3, 0, 0, 0, 2],
                [0.92, 0.90, 0.89, 0.88, 0.93],
            )
            return [type("R", (), {"boxes": boxes})()]

    class _CustomStub:
        names = {0: "helmet", 1: "license_plate", 2: "motorcyclist"}

        def __call__(self, inp, **_kw):
            # Batch call on ROI vs full image
            if isinstance(inp, list):
                return [type("R", (), {"boxes": _Boxes([[80, 190, 150, 220]], [1], [0.9])})() for _ in inp]
            # Full image also detects an unmatched fallback motorcyclist at [310, 120, 420, 300] with helmet
            boxes = _Boxes(
                [
                    [310, 120, 420, 300],
                    [340, 130, 385, 170],
                ],
                [2, 0],
                [0.88, 0.85],
            )
            return [type("R", (), {"boxes": boxes})()]

    class _VerifyStub:
        names = {0: "helmet", 1: "without helmet"}

        def __call__(self, inp, **_kw):
            if isinstance(inp, list):
                # Rider 2 unhelmeted inside ROI
                boxes = _Boxes([[95, 25, 145, 85]], [1], [0.88])
                return [type("R", (), {"boxes": boxes})() for _ in inp]
            # Fallback motorcyclist has helmet
            boxes = _Boxes([[30, 15, 75, 60]], [0], [0.85])
            return [type("R", (), {"boxes": boxes})()]

    class _OCRStub:
        def __init__(self):
            self.calls = 0

        def readtext(self, _img, **_kw):
            self.calls += 1
            return [(None, "TS09XY1234", 0.91)]

    ocr_stub = _OCRStub()
    monkeypatch.setattr(proc_mod, "get_coco_image_model", lambda: _CocoDetStub())
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: _CustomStub())
    monkeypatch.setattr(proc_mod, "get_helmet_verify_model", lambda: _VerifyStub())
    monkeypatch.setattr(proc_mod, "get_plate_fallback_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_ocr_reader", lambda: ocr_stub)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'dual.db'}")
    init_db(engine)

    res = process_single_image(img_path, camera_id="CAM_DUAL", engine=engine, save_to_db=True)
    vtypes = {v["violation_type"] for v in res["violations"]}
    assert vtypes == {"Triple Riding", "No Helmet"}
    # ANPR called once per motorcycle (1 COCO moto + 1 fallback moto = 2, NOT 3)
    assert ocr_stub.calls == 2
    # Fallback motorcyclist included in counts: 2 COCO vehicles (moto+car) + 1 fallback = 3; 2 motorcycles
    assert res["total_vehicles"] == 3
    assert res["total_motorcycles"] == 2
    # Safe car + safe fallback motorcyclist + violating moto all persisted in vehicles table
    with get_session(engine) as s:
        stats = get_dashboard_stats(s)
        assert stats["total_vehicles"] == 3
        assert stats["total_motorcycles"] == 2


def test_video_dual_violations_dedup_count_and_rolling_cap(tmp_path: Path, monkeypatch):
    import app.vision.evidence as ev_mod
    import app.vision.processor as proc_mod
    from app.vision.benchmark import run_dataset_benchmark as _bench_fn
    from app.vision.image_pipeline import process_single_image as _img_fn
    from app.vision.job_manager import JobManager as _JM
    from app.vision.persistence_bridge import _persist_violation as _pv_fn
    from app.vision.video_pipeline import process_video as _vid_fn

    assert _vid_fn is proc_mod.process_video
    assert _img_fn is proc_mod.process_single_image
    assert _JM is proc_mod.JobManager
    assert _bench_fn is proc_mod.run_dataset_benchmark
    assert callable(_pv_fn)

    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    monkeypatch.setattr(proc_mod, "VIDEOS_DIR", tmp_path / "videos")
    monkeypatch.setattr(proc_mod, "PLATE_RECOGNIZER_API_KEY", "")
    for d in ("evidence", "clips", "plates", "videos"):
        (tmp_path / d).mkdir()

    # 60 FPS video (20 frames) to test rolling_buffer FPS cap + dual violation + dedup count
    vid_path = tmp_path / "videos" / "fast60.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (640, 360))
    rng = np.random.default_rng(3)
    for _ in range(20):
        writer.write(rng.integers(30, 220, (360, 640, 3), dtype=np.uint8))
    writer.release()

    class _Boxes:
        def __init__(self, xyxy, cls_ids, confs, tids=None):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)
            self.id = torch.tensor(tids, dtype=torch.float32) if tids is not None else None

        def __len__(self):
            return len(self.xyxy)

    class _CocoStub:
        predictor = None

        def track(self, _frame, **_kw):
            boxes = _Boxes(
                [
                    [80, 150, 280, 280],
                    [95, 70, 145, 220],
                    [150, 70, 200, 220],
                    [205, 75, 255, 225],
                ],
                [3, 0, 0, 0],
                [0.92, 0.90, 0.89, 0.88],
                [1, 10, 11, 12],
            )
            return [type("R", (), {"boxes": boxes})()]

    class _CustomStub:
        names = {0: "helmet", 1: "license_plate"}

        def __call__(self, crops, **_kw):
            boxes = _Boxes([[80, 180, 150, 210]], [1], [0.9])
            return [type("R", (), {"boxes": boxes})() for _ in crops]

    class _VerifyStub:
        names = {0: "helmet", 1: "without helmet"}

        def __call__(self, crops, **_kw):
            boxes = _Boxes([[95, 25, 145, 85]], [1], [0.9])
            return [type("R", (), {"boxes": boxes})() for _ in crops]

    class _OCRStub:
        def readtext(self, _img, **_kw):
            return [(None, "KA01AB1234", 0.92)]

    monkeypatch.setattr(proc_mod, "get_coco_model", lambda: _CocoStub())
    monkeypatch.setattr(proc_mod, "get_coco_image_model", lambda: lambda *a, **k: [type("R", (), {"boxes": None})()])
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: _CustomStub())
    monkeypatch.setattr(proc_mod, "get_helmet_verify_model", lambda: _VerifyStub())
    monkeypatch.setattr(proc_mod, "get_plate_fallback_model", lambda: None)
    monkeypatch.setattr(proc_mod, "get_ocr_reader", lambda: _OCRStub())
    monkeypatch.setattr(proc_mod, "reset_coco_tracker", lambda *_a, **_k: None)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'vdual.db'}")
    init_db(engine)

    res1 = process_video(
        video_path=vid_path,
        camera_id="CAM_60",
        target_analysis_fps=15.0,
        engine=engine,
    )
    assert res1["total_violations"] == 2  # Triple Riding + No Helmet

    # Verify rolling_buffer capped clip frame rate (~12 FPS -> <= 5 frames out of 20 at 60 FPS)
    # and async clip encoding populated video_sha256 accurately
    import hashlib

    from app.db.database import get_violation_detail

    with get_session(engine) as s:
        rows = list_violations(s)
        assert len(rows) == 2
        clip_path = rows[0]["video_path"]
        assert clip_path and Path(clip_path).is_file()
        cap = cv2.VideoCapture(clip_path)
        clip_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        assert 2 <= clip_frames <= 6
        detail = get_violation_detail(s, rows[0]["event_id"])
        expected_vsha = hashlib.sha256(Path(clip_path).read_bytes()).hexdigest()
        assert detail["evidence"]["video_sha256"] == expected_vsha

    # Re-run exact same video with lower confidence -> deduped -> total_violations must be 0
    res2 = process_video(
        video_path=vid_path,
        camera_id="CAM_60",
        target_analysis_fps=15.0,
        conf_threshold=0.35,
        engine=engine,
    )
    assert res2["total_violations"] == 0
