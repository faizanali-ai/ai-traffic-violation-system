"""Unit and integration tests for vision association, voting, ANPR gate, geometry, and pipeline."""

from pathlib import Path

import cv2
import numpy as np

from app.vision.anpr import (
    clean_plate_text,
    preprocess_plate_crop,
    recognize_plate,
    validate_plate_text,
)
from app.vision.associator import (
    associate_riders_to_motorcycles,
    merge_roi_persons_for_triple_check,
    needs_triple_riding_recheck,
)
from app.vision.evidence import (
    apply_low_light_enhancement,
    apply_privacy_blur,
    draw_annotations,
    save_evidence_artifacts,
)
from app.vision.models_loader import classify_helmet_label
from app.vision.violation_engine import (
    BestFrameSelector,
    SlidingWindowVoter,
    TrajectoryAnalyzer,
    fuse_helmet_evidence,
)


def test_classify_helmet_label_checks_negative_terms_first():
    assert classify_helmet_label("  Without helmet") == "no_helmet"
    assert classify_helmet_label("no-helmet") == "no_helmet"
    assert classify_helmet_label("No_Helmet") == "no_helmet"
    assert classify_helmet_label("head") == "no_helmet"
    assert classify_helmet_label("bare_head") == "no_helmet"
    assert classify_helmet_label("headlight") == "unknown"
    assert classify_helmet_label("overhead") == "unknown"
    assert classify_helmet_label("overhead_helmet") == "helmet"
    assert classify_helmet_label("With helmet") == "helmet"
    assert classify_helmet_label("helmet") == "helmet"
    assert classify_helmet_label("motorcycle") == "unknown"


def test_conservative_helmet_fusion():
    # train2 detects helmet overlapping upper head -> always safe
    assert (
        fuse_helmet_evidence(
            train2_helmets=[([10, 10, 50, 50], 0.45)],
            verify_preds=[("no_helmet", 0.70, [10, 10, 50, 50])],
            head_box=[10, 10, 50, 50],
        )
        == "helmet"
    )
    # sharathhhhh says Without helmet >= 0.45 and no train2 helmet -> no_helmet
    assert (
        fuse_helmet_evidence(
            train2_helmets=[],
            verify_preds=[("no_helmet", 0.55, [10, 10, 50, 50])],
            head_box=[10, 10, 50, 50],
        )
        == "no_helmet"
    )
    # Weak / missing evidence -> uncertain (never invent violation)
    assert (
        fuse_helmet_evidence(
            train2_helmets=[],
            verify_preds=[("no_helmet", 0.30, [10, 10, 50, 50])],
            head_box=[10, 10, 50, 50],
        )
        == "uncertain"
    )


def test_associator_excludes_bystanders_and_gates_triple_riding():
    bikes = [{"bbox": [100, 150, 220, 260], "conf": 0.9, "track_id": 1}]
    persons = [
        {"bbox": [115, 90, 165, 220], "conf": 0.88, "track_id": 10},  # rider 1
        {"bbox": [160, 95, 205, 225], "conf": 0.85, "track_id": 11},  # rider 2
        {"bbox": [400, 100, 450, 240], "conf": 0.92, "track_id": 12},  # far bystander
    ]
    assoc = associate_riders_to_motorcycles(bikes, persons, frame_shape=(480, 640))
    assert len(assoc) == 1
    assert len(assoc[0]["riders"]) == 2
    assert needs_triple_riding_recheck(len(assoc[0]["riders"])) is True
    assert needs_triple_riding_recheck(1) is False

    # Low-conf ROI pass finds a 3rd pillion inside the crop without duplicating rider 1 or 2
    roi = assoc[0]["roi_bbox"]  # [x1, y1, x2, y2]
    # Express rider 1 (overlapping) and a new 3rd rider in crop-local coords
    roi_persons = [
        {"bbox": [115 - roi[0], 90 - roi[1], 165 - roi[0], 220 - roi[1]], "conf": 0.80},
        {"bbox": [185 - roi[0], 100 - roi[1], 220 - roi[0], 220 - roi[1]], "conf": 0.28},
    ]
    merged = merge_roi_persons_for_triple_check(
        bikes[0]["bbox"], assoc[0]["riders"], roi_persons, (roi[0], roi[1])
    )
    assert len(merged) == 3


def test_associator_velocity_coherence_rejects_opposite_pedestrian():
    bikes = [{"bbox": [100, 150, 220, 260], "conf": 0.9, "track_id": 1}]
    # Pedestrian overlaps edge of bike slightly but moves left (-20, 0) while bike moves right (+20, 0)
    persons = [{"bbox": [195, 110, 235, 230], "conf": 0.8, "track_id": 20}]
    velocities = {1: (20.0, 0.0), 20: (-20.0, 0.0)}
    assoc = associate_riders_to_motorcycles(
        bikes, persons, frame_shape=(480, 640), track_velocities=velocities
    )
    assert len(assoc[0]["riders"]) == 0


def test_sliding_window_voter_and_best_frame_selector():
    voter = SlidingWindowVoter(window_size=5, min_votes=3)
    assert voter.update(1, "No Helmet", True) is False
    assert voter.update(1, "No Helmet", False) is False
    assert voter.update(1, "No Helmet", True) is False
    assert voter.update(1, "No Helmet", True) is True  # 3 of 4 -> confirmed!
    # Deduplicated on subsequent frames for same track & violation type
    assert voter.update(1, "No Helmet", True) is False

    selector = BestFrameSelector()
    blurry = np.full((100, 100, 3), 128, dtype=np.uint8)
    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.putText(sharp, "MH10AB1234", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    selector.consider(1, blurry, [0, 0, 100, 100], raw_frame=blurry, frame_idx=1)
    selector.consider(1, sharp, [0, 0, 160, 160], raw_frame=sharp, frame_idx=2)
    best = selector.get_best(1)
    assert best is not None
    assert best["frame_idx"] == 2


def test_trajectory_analyzer_stop_line_and_wrong_side():
    traj = TrajectoryAnalyzer(stop_line_y=200, permitted_direction="down")
    # Vehicle moves upward (wrong way relative to "down") and crosses stop_line_y=200
    ys = [240, 225, 210, 195, 180, 165]
    events = []
    for idx, y in enumerate(ys):
        res = traj.update(track_id=5, bbox=[100, y - 20, 160, y + 20], frame_idx=idx)
        events.extend(res)
    assert "Wrong-Side Driving" in events
    assert "Stop-Line Violation" in events


def test_anpr_anti_fabrication_and_preprocessing():
    assert clean_plate_text(" mh-10 ab 1234 ") == "MH10AB1234"
    assert validate_plate_text("MH10AB1234", 0.85) == ("MH10AB1234", 0.85)
    assert validate_plate_text("MH10AB1234", 0.20) == ("Not Recognized", 0.0)
    assert validate_plate_text("123456", 0.90) == ("Not Recognized", 0.0)
    assert validate_plate_text("ABCDEF", 0.90) == ("Not Recognized", 0.0)
    assert validate_plate_text("A1", 0.90) == ("Not Recognized", 0.0)

    crop = np.full((30, 80, 3), 60, dtype=np.uint8)
    enhanced = preprocess_plate_crop(crop)
    assert 80 <= enhanced.shape[0] <= 140 and enhanced.shape[1] >= 180

    med_crop = np.full((110, 260, 3), 60, dtype=np.uint8)
    med_enhanced = preprocess_plate_crop(med_crop)
    assert med_enhanced.shape[:2] == (110, 260)

    big_crop = np.full((260, 600, 3), 60, dtype=np.uint8)
    big_enhanced = preprocess_plate_crop(big_crop)
    assert big_enhanced.shape[0] == 140


def test_low_light_privacy_blur_and_evidence_artifacts(tmp_path: Path, monkeypatch):
    import app.vision.evidence as ev_mod

    monkeypatch.setattr(ev_mod, "EVIDENCE_DIR", tmp_path / "evidence")
    monkeypatch.setattr(ev_mod, "CLIPS_DIR", tmp_path / "clips")
    monkeypatch.setattr(ev_mod, "PLATES_DIR", tmp_path / "plates")
    (tmp_path / "evidence").mkdir()
    (tmp_path / "clips").mkdir()
    (tmp_path / "plates").mkdir()

    dark = np.full((240, 320, 3), 25, dtype=np.uint8)
    bright = apply_low_light_enhancement(dark)
    assert float(bright.mean()) > float(dark.mean())

    textured = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    blurred = apply_privacy_blur(
        textured,
        keep_boxes=[[10, 10, 80, 80]],
        blur_boxes=[[15, 15, 60, 60], [200, 100, 260, 160]],
    )
    # Kept region untouched, bystander region blurred
    assert np.array_equal(blurred[10:80, 10:80], textured[10:80, 10:80])
    assert not np.array_equal(blurred[100:160, 200:260], textured[100:160, 200:260])

    annotated = draw_annotations(
        dark.copy(),
        tracks=[{"track_id": 1, "vehicle_id": "BIKE_001", "bbox": [40, 40, 140, 180], "label": "Motorcycle", "violation": "No Helmet", "conf": 0.91}],
        extra_boxes=[{"bbox": [60, 45, 95, 75], "label": "helmet", "conf": 0.88, "kind": "helmet"}],
        stop_line_y=200,
    )
    plate_crop = np.full((30, 90, 3), 200, dtype=np.uint8)
    frames = [dark.copy() for _ in range(10)]
    paths = save_evidence_artifacts(
        event_id="EVT_0001",
        raw_frame=dark,
        annotated_frame=annotated,
        plate_crop=plate_crop,
        timestamp_str="2026-11-28 10:55:00",
        camera_id="CAM_01",
        vehicle_id="BIKE_001",
        violation_label="No Helmet",
        rolling_frames=frames,
        fps=10.0,
    )
    assert Path(paths["image_path"]).is_file()
    assert Path(paths["raw_image_path"]).is_file()
    assert Path(paths["number_plate_crop"]).is_file()
    assert paths["video_path"] is not None and Path(paths["video_path"]).is_file()


def test_per_rider_helmet_fusion_and_best_frame_selector_sync():
    train2_helmets = [([10, 10, 45, 45], 0.85)]
    verify_preds = [
        ("helmet", 0.80, [10, 10, 45, 45]),
        ("no_helmet", 0.88, [70, 12, 105, 48]),
    ]
    assert fuse_helmet_evidence(train2_helmets, verify_preds, head_box=[10, 10, 45, 45]) == "helmet"
    assert fuse_helmet_evidence(train2_helmets, verify_preds, head_box=[70, 12, 105, 48]) == "no_helmet"

    selector = BestFrameSelector()
    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.putText(sharp, "KA01AB1234", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    blurry = np.full((100, 100, 3), 128, dtype=np.uint8)

    assert selector.consider(1, sharp, [0, 0, 160, 160], raw_frame=sharp, frame_idx=0, blur_boxes=[[10, 10, 30, 30]])
    selector.attach_plate_boxes(1, 0, [[20, 100, 100, 130]])
    assert not selector.consider(1, blurry, [0, 0, 100, 100], raw_frame=blurry, frame_idx=1)
    selector.attach_plate_boxes(1, 1, [[99, 99, 120, 110]])

    best = selector.get_best(1)
    assert best is not None
    assert best["frame_idx"] == 0
    assert best["plate_boxes"] == [[20, 100, 100, 130]]
    assert best["blur_boxes"] == [[10, 10, 30, 30]]

    selector.prune_stale(current_frame_idx=200, max_age_frames=100)
    assert selector.get_best(1) is None


def test_recognize_plate_box_priority():
    class _StubOCR:
        def readtext(self, _img):
            return [(None, "MH12AB9999", 0.91)]

    class _StubBoxes:
        def __init__(self, xyxy, confs):
            import torch
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)
        def __len__(self):
            return len(self.xyxy)

    class _StubFallback:
        def __init__(self):
            self.called = False
        def __call__(self, _img, conf=0.25, verbose=False):
            self.called = True
            return [type("R", (), {"boxes": _StubBoxes([[10, 20, 90, 50]], [0.8])})()]

    crop = np.full((120, 200, 3), 240, dtype=np.uint8)
    fb = _StubFallback()
    res_known = recognize_plate(crop, plate_boxes=[[20, 70, 140, 105]], ocr_reader=_StubOCR(), fallback_plate_model=fb)
    assert res_known["plate_text"] == "MH12AB9999"
    assert res_known["plate_bbox"] == [20, 70, 140, 105]
    assert fb.called is False

    res_fb = recognize_plate(crop, plate_boxes=None, ocr_reader=_StubOCR(), fallback_plate_model=fb)
    assert fb.called is True
    assert res_fb["plate_bbox"] == [10, 20, 90, 50]

    res_roi = recognize_plate(crop, plate_boxes=None, ocr_reader=_StubOCR(), fallback_plate_model=None)
    assert res_roi["plate_bbox"] == [int(200 * 0.15), int(120 * 0.55), int(200 * 0.85), int(120 * 0.95)]


def test_exclusive_rider_ownership_and_tiny_head_rejection():
    # Two side-by-side bikes sharing horizontal space: each person goes to at most 1 bike
    bikes = [
        {"bbox": [100, 150, 190, 260], "conf": 0.9, "track_id": 1},
        {"bbox": [185, 150, 275, 260], "conf": 0.9, "track_id": 2},
    ]
    persons = [
        {"bbox": [120, 80, 170, 220], "conf": 0.9, "track_id": 10},   # bike 1 rider
        {"bbox": [195, 80, 245, 220], "conf": 0.9, "track_id": 11},   # bike 2 rider
        {"bbox": [235, 85, 275, 225], "conf": 0.9, "track_id": 12},   # bike 2 pillion
    ]
    assoc = associate_riders_to_motorcycles(bikes, persons, frame_shape=(480, 640))
    assert [r["track_id"] for r in assoc[0]["riders"]] == [10]
    assert [r["track_id"] for r in assoc[1]["riders"]] == [11, 12]

    # Excluded boxes prevent bike 2's ROI check from stealing bike 1's rider
    roi2 = assoc[1]["roi_bbox"]
    merged = merge_roi_persons_for_triple_check(
        bikes[1]["bbox"],
        assoc[1]["riders"],
        [{"bbox": [120 - roi2[0], 80 - roi2[1], 170 - roi2[0], 220 - roi2[1]], "conf": 0.6}],
        (roi2[0], roi2[1]),
        excluded_boxes=[r["bbox"] for r in assoc[0]["riders"]],
    )
    assert len(merged) == 2

    # Tiny <14px verify_model no_helmet blob must stay uncertain (prevents distant false positives)
    assert (
        fuse_helmet_evidence(
            train2_helmets=[],
            verify_preds=[("no_helmet", 0.70, [10, 10, 20, 20])],
            head_box=[10, 10, 25, 25],
        )
        == "uncertain"
    )


def test_helmet_ioa_best_plate_entry_and_trajectory_jitter_guard():
    # Small helmet inside large head_box has IoU ~0.06 (<0.1) but IoA=1.0 (>=0.35) -> helmet
    assert (
        fuse_helmet_evidence(
            train2_helmets=[([30, 20, 60, 50], 0.65)],
            verify_preds=[],
            head_box=[0, 0, 100, 150],
        )
        == "helmet"
    )
    # Barely touching helmet (overlap 10x40=400 out of 1600 -> IoA=0.25 < 0.35) must not match
    assert (
        fuse_helmet_evidence(
            train2_helmets=[([90, 20, 130, 60], 0.65)],
            verify_preds=[],
            head_box=[0, 0, 100, 150],
        )
        == "uncertain"
    )

    # BestFrameSelector preserves plate detections from a slightly less sharp frame in best_plate_entry
    selector = BestFrameSelector()
    noisy_sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    noisy_sharp[::2, ::2] = 255
    plate_frame = np.zeros((160, 160, 3), dtype=np.uint8)
    cv2.rectangle(plate_frame, (20, 40), (120, 120), (200, 200, 200), 2)

    assert selector.consider(1, noisy_sharp, [0, 0, 160, 160], raw_frame=noisy_sharp, frame_idx=0)
    assert not selector.consider(1, plate_frame, [0, 0, 160, 160], raw_frame=plate_frame, frame_idx=1)
    selector.attach_plate_boxes(1, 1, [[30, 90, 110, 115]])

    best = selector.get_best(1)
    best_plate = selector.get_best_plate(1)
    assert best is not None and best["frame_idx"] == 0
    assert best_plate is not None
    assert best_plate["frame_idx"] == 1
    assert best_plate["plate_boxes"] == [[30, 90, 110, 115]]

    # TrajectoryAnalyzer jitter guard suppresses tiny wobbles across stop_line_y
    traj_jitter = TrajectoryAnalyzer(stop_line_y=200, analysis_fps=10.0)
    for idx, y in enumerate([201, 199, 201, 199, 201, 199]):
        assert traj_jitter.update(1, [100, y - 20, 160, y + 20], frame_idx=idx) == []

    # Low-FPS / strided TrajectoryAnalyzer still detects crossing & wrong-side
    traj_strided = TrajectoryAnalyzer(
        stop_line_y=200, permitted_direction="down", analysis_fps=2.0, stride=12
    )
    events = []
    for idx, y in zip([0, 12, 24], [240, 210, 180]):
        events.extend(traj_strided.update(2, [100, y - 20, 160, y + 20], frame_idx=idx))
    assert "Stop-Line Violation" in events
    assert "Wrong-Side Driving" in events


def test_anpr_multiline_sort_weighted_conf_and_api_fallback(monkeypatch):
    import app.vision.anpr as anpr_mod
    from app.vision.models_loader import INFERENCE_LOCK

    lock_states_in_http: list[bool] = []

    class _FakeResp:
        status_code = 200

        def json(self):
            return {"results": [{"plate": "", "score": 0.1}]}

    def _fake_post(*_a, **_kw):
        lock_states_in_http.append(INFERENCE_LOCK.locked())
        return _FakeResp()

    monkeypatch.setattr(anpr_mod.requests, "post", _fake_post)

    class _MultiLineOCR:
        def readtext(self, _img, **_kw):
            return [
                ([[10, 50], [90, 50], [90, 80], [10, 80]], "AB1234", 0.90),
                ([[55, 10], [95, 10], [95, 40], [55, 40]], "09", 0.80),
                ([[10, 10], [50, 10], [50, 40], [10, 40]], "TS", 0.50),
            ]

    crop = np.full((100, 200, 3), 230, dtype=np.uint8)
    res = recognize_plate(
        crop,
        plate_boxes=[[0, 0, 200, 100]],
        ocr_reader=_MultiLineOCR(),
        api_key="dummy-key",
    )
    assert lock_states_in_http == [False]
    assert res["plate_text"] == "TS09AB1234"
    # Weighted mean: (2*0.50 + 2*0.80 + 6*0.90) / 10 = 0.80
    assert res["ocr_confidence"] == 0.8


def test_auto_low_light_and_native_res_plate_crop(tmp_path: Path, monkeypatch):
    import cv2
    import torch

    import app.vision.processor as proc_mod
    from app.vision.evidence import is_low_light_frame
    from app.vision.image_pipeline import process_single_image
    from app.vision.models_loader import CustomPlateOCRReader

    assert is_low_light_frame(np.full((64, 64, 3), 40, dtype=np.uint8)) is True
    assert is_low_light_frame(np.full((64, 64, 3), 140, dtype=np.uint8)) is False

    # Verify tiny plate crop upscales smoothly (not blocky nearest/INTER_AREA)
    cfg_path = tmp_path / "plate_config.yaml"
    cfg_path.write_text(
        "max_plate_slots: 10\nalphabet: 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_\n"
        "pad_char: _\nimg_height: 70\nimg_width: 140\nimage_color_mode: rgb\n",
        encoding="utf-8",
    )

    class _FakeSess:
        def get_inputs(self):
            return [type("M", (), {"name": "input", "shape": [None, 70, 140, 3], "type": "tensor(uint8)"})()]

    reader = CustomPlateOCRReader(tmp_path / "dummy.onnx", cfg_path, session=_FakeSess())
    grad = np.tile(np.linspace(20, 220, 40, dtype=np.uint8)[None, :, None], (20, 1, 3))
    prepared = reader._prepare_input(grad)
    assert prepared.shape == (1, 70, 140, 3)
    # Smooth Lanczos4 interpolation produces > 40 distinct intensity steps across 140px
    assert len(np.unique(prepared[0, 35, :, 0])) > 40

    # Verify process_single_image crops plate at native resolution (>1280px) instead of downscaled frame
    hi_res = np.full((1920, 2560, 3), 140, dtype=np.uint8)
    img_path = tmp_path / "hires.jpg"
    cv2.imwrite(str(img_path), hi_res)

    seen_crop_widths: list[int] = []

    class _Boxes:
        def __init__(self, xyxy, cls_ids, confs):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)

        def __len__(self):
            return len(self.xyxy)

    class _CocoStub:
        def __call__(self, _frame, **_kw):
            # frame is resized to 1280x960 (scale = 0.5 of 2560x1920)
            boxes = _Boxes([[200, 300, 600, 750], [260, 150, 420, 550]], [3, 0], [0.92, 0.90])
            return [type("R", (), {"boxes": boxes})()]

    class _CustomStub:
        names = {0: "helmet", 1: "no_helmet", 2: "license_plate", 3: "motorcyclist"}

        def __call__(self, inp, **_kw):
            if isinstance(inp, list):
                boxes = _Boxes([[40, 30, 140, 120], [100, 360, 260, 420]], [1, 2], [0.90, 0.92])
                return [type("R", (), {"boxes": boxes})() for _ in inp]
            return [type("R", (), {"boxes": None})()]

    class _CapOCR:
        def read_plate(self, crop):
            seen_crop_widths.append(crop.shape[1])
            return "MH12AB1234", 0.95

    monkeypatch.setattr(proc_mod, "get_coco_image_model", lambda: _CocoStub())
    monkeypatch.setattr(proc_mod, "get_custom_traffic_model", lambda: _CustomStub())
    monkeypatch.setattr(proc_mod, "get_ocr_reader", lambda: _CapOCR())

    process_single_image(img_path, save_to_db=False)
    assert seen_crop_widths
    # In 1280x960 frame the plate box width is 160px; at native 2560x1920 it must be ~320px
    assert seen_crop_widths[0] >= 300
