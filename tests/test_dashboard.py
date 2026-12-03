"""Tests for dashboard safety helpers and report generation."""

from pathlib import Path

from app.dashboard.main import (
    _build_markdown_report,
    _clear_staged_uploads,
    _safe_delete_file,
    _safe_filename,
    _save_uploaded_bytes,
)


def test_safe_filename_upload_and_delete_containment(tmp_path: Path):
    assert _safe_filename("../../etc/passwd") == "passwd"
    assert _safe_filename("...my video (1).mp4") == "my_video__1_.mp4"

    uploads = tmp_path / "uploads"
    outside = tmp_path / "keep.mp4"
    outside.write_bytes(b"protected")

    saved = _save_uploaded_bytes("../evil/sample.mp4", b"video-bytes", base_dir=uploads)
    assert saved.parent == uploads.resolve()
    assert saved.read_bytes() == b"video-bytes"

    assert _safe_delete_file(outside, allowed_root=uploads) is False
    assert outside.exists()
    assert _safe_delete_file(saved, allowed_root=uploads) is True
    assert not saved.exists()


def test_build_markdown_report_contains_metrics_and_limitations():
    metrics = {
        "verified_precision": 0.9,
        "approved": 9,
        "rejected": 1,
        "plate_recognition_rate": 0.5,
        "unreadable_rate": 0.5,
        "avg_processing_fps": 14.2,
        "completed_runs": 1,
        "avg_ocr_latency_ms": 120.0,
    }
    stats = {
        "total_vehicles": 38,
        "total_motorcycles": 27,
        "total_violations": 2,
        "no_helmet_count": 1,
        "triple_riding_count": 1,
        "other_violations_count": 0,
    }
    md = _build_markdown_report(metrics, stats, bench=None)
    assert "90.0%" in md
    assert "Not Recognized" in md


def test_clear_staged_uploads_removes_files_and_resets_state(tmp_path: Path):
    uploads = tmp_path / "uploads"
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"keep-me")

    f1 = _save_uploaded_bytes("a.jpg", b"img-a", base_dir=uploads)
    f2 = _save_uploaded_bytes("b.png", b"img-b", base_dir=uploads)
    assert f1.is_file() and f2.is_file()

    fake_state = {
        "upload_uploads_a.jpg_5": str(f1),
        "upload_uploads_b.png_5": str(f2),
        "photo_results": [{"source_name": "a.jpg"}],
        "unrelated_key": "preserve",
        "photo_uploader_nonce": 0,
    }
    removed = _clear_staged_uploads(uploads_dir=uploads, session_state=fake_state)

    assert removed == 2
    assert not f1.exists()
    assert not f2.exists()
    assert outside.exists()
    assert "upload_uploads_a.jpg_5" not in fake_state
    assert "upload_uploads_b.png_5" not in fake_state
    assert "photo_results" not in fake_state
    assert fake_state["unrelated_key"] == "preserve"
    assert fake_state["photo_uploader_nonce"] == 1


def test_clear_staged_uploads_scoped_video_vs_reset(tmp_path: Path, monkeypatch):
    import app.dashboard.main as dash_mod

    monkeypatch.setattr(dash_mod, "VIDEOS_DIR", tmp_path)
    p_file = _save_uploaded_bytes("p.jpg", b"photo", base_dir=tmp_path / "uploads")
    v_file = _save_uploaded_bytes("v.mp4", b"video", base_dir=tmp_path / "video_uploads")

    state = {
        "upload_uploads_p.jpg_5": str(p_file),
        "upload_video_uploads_v.mp4_5": str(v_file),
        "photo_results": [{"source_name": "p.jpg"}],
        "last_video_path": str(v_file),
        "active_video_run_id": 7,
        "photo_uploader_nonce": 0,
        "video_uploader_nonce": 0,
    }

    # Scoped video clear leaves staged photo untouched
    removed_v = _clear_staged_uploads(
        session_state=state,
        subdir="video_uploads",
        nonce_key="video_uploader_nonce",
        result_keys=("last_video_path",),
    )
    assert removed_v == 1
    assert not v_file.exists()
    assert p_file.exists()
    assert "upload_uploads_p.jpg_5" in state
    assert "last_video_path" not in state
    assert state["video_uploader_nonce"] == 1
    assert state["photo_uploader_nonce"] == 0

    # Full reset_all_uploaders clears remaining staged photo & active run keys
    removed_all = _clear_staged_uploads(session_state=state, reset_all_uploaders=True)
    assert removed_all == 1
    assert not p_file.exists()
    assert "photo_results" not in state
    assert "active_video_run_id" not in state
    assert state["photo_uploader_nonce"] == 1
    assert state["video_uploader_nonce"] == 2


def test_theme_helpers_escape_xss_and_discover_sample_videos(tmp_path: Path):
    from app.dashboard.theme import kpi_card, plate_chip_html, status_badge_html
    from app.dashboard.views_monitor import discover_sample_videos

    chip_valid = plate_chip_html("mh10ab1234", repeat_count=3)
    assert "MH10AB1234" in chip_valid
    assert "REPEAT 3x" in chip_valid
    assert "civic-plate" in chip_valid

    chip_missing = plate_chip_html("Not Recognized")
    assert "NOT RECOGNIZED" in chip_missing
    assert "civic-plate-unreadable" in chip_missing

    badge = status_badge_html("<script>alert(1)</script>")
    assert "<script>" not in badge
    assert "&lt;script&gt;" in badge

    card = kpi_card("Violations", "4", sub="<b>test</b>", tone="vermilion")
    assert "border-left: 3px solid #D92D20" in card
    assert "&lt;b&gt;test&lt;/b&gt;" in card

    # Video discovery excludes annotated_run_*, temp files, and subdirectories
    (tmp_path / "street_cam.mp4").write_bytes(b"v")
    (tmp_path / "annotated_run_1.mp4").write_bytes(b"v")
    (tmp_path / "annotated_run_1.tmp.mp4").write_bytes(b"v")
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "video_uploads").mkdir()
    (tmp_path / "video_uploads" / "uploaded.mp4").write_bytes(b"v")

    discovered = discover_sample_videos(tmp_path)
    assert [p.name for p in discovered] == ["street_cam.mp4"]


def test_sync_split_photo_selection_allows_empty_and_drops_stale(tmp_path: Path):
    from app.dashboard.views_monitor import sync_split_photo_selection

    p1 = tmp_path / "split_a_1.jpg"
    p2 = tmp_path / "split_a_2.jpg"
    p3 = tmp_path / "split_b_1.jpg"
    split_a = [p1, p2]
    split_b = [p3]

    # Empty selection stays empty (never auto-selects first photo)
    state: dict = {"photo_sample_select": []}
    sync_split_photo_selection(state, split_a)
    assert state["photo_sample_select"] == []

    # Switching splits drops stale paths from old split and leaves empty
    state = {"photo_sample_select": [p1]}
    sync_split_photo_selection(state, split_b)
    assert state["photo_sample_select"] == []

    # Valid selection in the active split is preserved
    state = {"photo_sample_select": [p2]}
    sync_split_photo_selection(state, split_a)
    assert state["photo_sample_select"] == [p2]


def test_polling_reruns_app_scope_and_deferred_mp4_download(tmp_path: Path, monkeypatch):
    import app.dashboard.views_monitor as vm

    out_mp4 = tmp_path / "annotated_run_1.mp4"
    out_mp4.write_bytes(b"mp4-bytes")

    rerun_calls: list[dict] = []
    download_calls: list[dict] = []

    class _DummyCol:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def markdown(self, *args, **kwargs):
            pass

        def image(self, *args, **kwargs):
            pass

        def video(self, *args, **kwargs):
            pass

        def info(self, *args, **kwargs):
            pass

        def caption(self, *args, **kwargs):
            pass

        def dataframe(self, *args, **kwargs):
            pass

        def download_button(self, label, **kwargs):
            download_calls.append({"label": label, **kwargs})
            return False

    class _FakeSt:
        session_state: dict = {}

        def rerun(self, **kwargs):
            rerun_calls.append(kwargs)

        def progress(self, *args, **kwargs):
            pass

        def columns(self, spec):
            n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
            return [_DummyCol() for _ in range(n)]

        def markdown(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

        def video(self, *args, **kwargs):
            pass

        def download_button(self, label, **kwargs):
            download_calls.append({"label": label, **kwargs})
            return False

        def caption(self, *args, **kwargs):
            pass

        def dataframe(self, *args, **kwargs):
            pass

        def info(self, *args, **kwargs):
            pass

    monkeypatch.setattr(vm, "st", _FakeSt())
    import app.dashboard.theme as theme_mod
    monkeypatch.setattr(theme_mod, "st", vm.st)

    class _DoneJobManager:
        def is_running(self):
            return False

        def get_status(self, run_id):
            return {
                "run_id": run_id,
                "video_name": "sample.mp4",
                "status": "completed",
                "progress": 1.0,
                "processed_frames": 10,
                "total_frames": 10,
                "processing_fps": 12.0,
                "total_vehicles": 2,
                "total_motorcycles": 1,
                "total_violations": 0,
                "output_video_path": str(out_mp4),
            }

        def get_latest_preview_jpeg(self):
            return None

        def get_recent_events(self):
            return []

        def get_last_error(self):
            return None

    # Calling the unwrapped fragment body directly
    fn = getattr(vm._render_live_video_monitor_polling, "__wrapped__", vm._render_live_video_monitor_polling)
    fn(1, _DoneJobManager())

    assert rerun_calls == [{"scope": "app"}]
    assert len(download_calls) == 1
    assert callable(download_calls[0]["data"])
    assert download_calls[0]["data"]() == b"mp4-bytes"


def test_corrupt_video_shows_error_and_delete_button_and_caches_calibration(
    tmp_path: Path, monkeypatch
):
    import app.dashboard.views_monitor as vm
    from app.db.database import create_db_engine, init_db

    corrupt_vid = tmp_path / "video_uploads" / "bad.mp4"
    corrupt_vid.parent.mkdir(parents=True)
    corrupt_vid.write_bytes(b"not-a-valid-mp4")

    errors: list[str] = []
    buttons: list[str] = []
    clear_calls: list[dict] = []

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def radio(self, *args, **kwargs):
            return "Upload Video"

        def file_uploader(self, *args, **kwargs):
            return None

        def text_input(self, *args, **kwargs):
            return "CAM_01"

        def slider(self, *args, **kwargs):
            return kwargs.get("value", 10)

        def toggle(self, *args, **kwargs):
            return kwargs.get("value", False)

        def selectbox(self, *args, **kwargs):
            opts = kwargs.get("options") or (args[1] if len(args) > 1 else ["Auto"])
            return opts[0]

        def expander(self, *args, **kwargs):
            return _DummyCtx()

        def markdown(self, *args, **kwargs):
            pass

        def divider(self):
            pass

        def checkbox(self, *args, **kwargs):
            return kwargs.get("value", False)

        def error(self, msg, *args, **kwargs):
            errors.append(msg)

        def info(self, *args, **kwargs):
            pass

        def button(self, label, *args, **kwargs):
            buttons.append(label)
            return label == "Delete Staged Video"

        def success(self, *args, **kwargs):
            pass

    class _FakeSt:
        session_state = {"last_video_path": str(corrupt_vid)}

        def columns(self, spec):
            n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
            return [_DummyCtx() for _ in range(n)]

        def radio(self, *args, **kwargs):
            return "Upload Video"

        def file_uploader(self, *args, **kwargs):
            return None

        def text_input(self, *args, **kwargs):
            return "CAM_01"

        def slider(self, *args, **kwargs):
            return kwargs.get("value", 10)

        def toggle(self, *args, **kwargs):
            return kwargs.get("value", False)

        def selectbox(self, *args, **kwargs):
            opts = kwargs.get("options") or (args[1] if len(args) > 1 else ["Auto"])
            return opts[0]

        def expander(self, *args, **kwargs):
            return _DummyCtx()

        def markdown(self, *args, **kwargs):
            pass

        def divider(self):
            pass

        def checkbox(self, *args, **kwargs):
            return kwargs.get("value", False)

        def info(self, *args, **kwargs):
            pass

        def error(self, msg, *args, **kwargs):
            errors.append(msg)

        def button(self, label, *args, **kwargs):
            buttons.append(label)
            return label == "Delete Staged Video"

        def success(self, *args, **kwargs):
            pass

        def rerun(self, **kwargs):
            pass

    monkeypatch.setattr(vm, "st", _FakeSt())
    import app.dashboard.theme as theme_mod
    monkeypatch.setattr(theme_mod, "st", vm.st)

    cal_calls = {"n": 0}

    def _fake_extract(path, *, low_light=False):
        cal_calls["n"] += 1
        return None, {}

    monkeypatch.setattr(vm, "extract_video_calibration_frame", _fake_extract)

    engine = create_db_engine(f"sqlite:///{tmp_path / 'ui.db'}")
    init_db(engine)

    class _IdleJM:
        def is_running(self):
            return False

        def get_active_run_id(self):
            return None

        def get_status(self, run_id):
            return None

    vm.render_video_tab(
        engine=engine,
        job_manager=_IdleJM(),
        save_uploaded_file_fn=lambda f, d: corrupt_vid,
        clear_staged_uploads_fn=lambda **kw: (clear_calls.append(kw) or 1),
        videos_dir=tmp_path,
    )
    assert any("bad.mp4" in e or "corrupt" in e.lower() or "decode" in e.lower() for e in errors)
    assert "Delete Staged Video" in buttons
    assert len(clear_calls) == 1

    # Verify calibration caching helper keys by (str(path), mtime_ns, low_light)
    vm.get_cached_calibration_frame.clear()
    vm.get_cached_calibration_frame(str(corrupt_vid), corrupt_vid.stat().st_mtime_ns, False)
    vm.get_cached_calibration_frame(str(corrupt_vid), corrupt_vid.stat().st_mtime_ns, False)
    assert cal_calls["n"] == 2  # 1 from render_video_tab + 1 cached call
    vm.get_cached_calibration_frame(str(corrupt_vid), corrupt_vid.stat().st_mtime_ns, True)
    assert cal_calls["n"] == 3


def test_local_date_range_to_utc_and_records_csv_sanitization(tmp_path: Path, monkeypatch):
    from datetime import UTC, date, datetime
    from datetime import time as dt_time

    import app.dashboard.views_forensics as vf
    from app.db.database import (
        create_db_engine,
        create_violation_with_evidence,
        get_session,
        init_db,
        upsert_camera,
    )

    # Verify local_date_range_to_utc converts local boundaries to naive UTC matching Python's local tz
    d0 = date(2026, 6, 15)
    d1 = date(2026, 6, 15)
    utc_from, utc_to = vf.local_date_range_to_utc((d0, d1))
    expected_from = datetime.combine(d0, dt_time.min).astimezone().astimezone(UTC).replace(tzinfo=None)
    expected_to = datetime.combine(d1, dt_time.max).astimezone().astimezone(UTC).replace(tzinfo=None)
    assert utc_from == expected_from
    assert utc_to == expected_to
    assert vf.local_date_range_to_utc(()) == (None, None)

    # Verify render_records_tab neutralizes formula injection in downloaded CSV
    engine = create_db_engine(f"sqlite:///{tmp_path / 'csv_sec.db'}")
    init_db(engine)
    img = tmp_path / "ev.jpg"
    img.write_bytes(b"img")
    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1")
        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="=HYPERLINK(\"http://evil\",\"click\")",
            confidence_score=0.9,
            camera_id="CAM_01",
            image_path=str(img),
        )

    downloads: list[dict] = []

    class _Col:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def selectbox(self, _label, opts, **_kw):
            return opts[0]

        def text_input(self, *_a, **_kw):
            return ""

        def date_input(self, *_a, **_kw):
            return ()

        def download_button(self, label, **kwargs):
            downloads.append({"label": label, **kwargs})
            return False

        def multiselect(self, *_a, **_kw):
            return []

        def checkbox(self, *_a, **_kw):
            return False

        def button(self, *_a, **_kw):
            return False

    class _Expander:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeSt:
        session_state: dict = {}

        def columns(self, spec):
            n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
            return [_Col() for _ in range(n)]

        def markdown(self, *_a, **_kw):
            pass

        def dataframe(self, *_a, **_kw):
            pass

        def expander(self, *_a, **_kw):
            return _Expander()

        def info(self, *_a, **_kw):
            pass

        def button(self, *_a, **_kw):
            return False

        def multiselect(self, *_a, **_kw):
            return []

        def checkbox(self, *_a, **_kw):
            return False

    monkeypatch.setattr(vf, "st", _FakeSt())
    import app.dashboard.theme as theme_mod
    monkeypatch.setattr(theme_mod, "st", vf.st)

    vf.render_records_tab(engine, lambda: None)
    csv_dl = [d for d in downloads if d["label"] == "Download CSV"][0]
    csv_text = csv_dl["data"].decode("utf-8")
    assert "'=HYPERLINK" in csv_text
    assert "\n=HYPERLINK" not in csv_text and ",=HYPERLINK" not in csv_text


def test_automated_photo_and_video_scan_helpers():
    import app.dashboard.views_monitor as vm

    fps_short, every_short = vm.select_optimal_video_fps(native_fps=30.0, total_frames=90)
    assert every_short is True
    assert fps_short == 30.0

    fps_long, every_long = vm.select_optimal_video_fps(native_fps=30.0, total_frames=900)
    assert every_long is False
    assert fps_long == 10.0

    state: dict = {}
    sig_a = ("a.jpg", "CAM_01", 0.4, "Auto", True, True)
    sig_b = ("b.jpg", "CAM_01", 0.4, "Auto", True, True)
    assert vm.should_auto_run_signature(state, "auto_photo_sig", sig_a) is True
    assert vm.should_auto_run_signature(state, "auto_photo_sig", sig_a) is False
    assert vm.should_auto_run_signature(state, "auto_photo_sig", sig_b) is True


def test_eval_tab_auto_retention_and_custom_benchmark(tmp_path: Path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    import app.dashboard.views_forensics as vf
    from app.db.database import (
        create_db_engine,
        create_violation_with_evidence,
        get_session,
        init_db,
        upsert_camera,
    )

    engine = create_db_engine(f"sqlite:///{tmp_path / 'eval_auto.db'}")
    init_db(engine)
    old_ts = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=45)
    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "CAM_01", "Gate")
        create_violation_with_evidence(
            s,
            camera_id="CAM_01",
            vehicle_id="BIKE_OLD",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH12OLD1",
            ocr_confidence=0.9,
            rider_count=1,
            confidence_score=0.9,
            image_path="",
            timestamp=old_ts,
        )
        create_violation_with_evidence(
            s,
            camera_id="CAM_01",
            vehicle_id="BIKE_NEW",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH12NEW1",
            ocr_confidence=0.9,
            rider_count=1,
            confidence_score=0.9,
            image_path="",
        )

    state: dict = {}
    purged_1 = vf.run_auto_retention_purge_once(engine, state, retention_days=30)
    assert purged_1 == 1
    assert state["auto_retention_last_purged"] == 1
    # Second call in same session is a no-op
    assert vf.run_auto_retention_purge_once(engine, state, retention_days=30) is None

    rendered_text: list[str] = []
    expanders: list[str] = []

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def markdown(self, msg, *_a, **_kw):
            rendered_text.append(str(msg))

        def caption(self, msg, *_a, **_kw):
            rendered_text.append(str(msg))

        def info(self, msg, *_a, **_kw):
            rendered_text.append(str(msg))

        def dataframe(self, *_a, **_kw):
            pass

        def download_button(self, *_a, **_kw):
            pass

        def selectbox(self, *_a, **kwargs):
            opts = kwargs.get("options") or ["test"]
            return opts[0]

        def button(self, *_a, **_kw):
            return False

        def number_input(self, *_a, **kwargs):
            return kwargs.get("value", 30)

        def checkbox(self, *_a, **_kwargs):
            return False

        def columns(self, spec):
            n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
            return [_Ctx() for _ in range(n)]

    class _FakeSt(_Ctx):
        session_state = state

        def expander(self, label, **_kw):
            expanders.append(label)
            return _Ctx()

    monkeypatch.setattr(vf, "st", _FakeSt())
    import app.dashboard.theme as theme_mod

    monkeypatch.setattr(theme_mod, "st", vf.st)

    vf.render_evaluation_tab(
        engine,
        lambda *_a: "# report",
        lambda *_a, **_kw: 0,
        lambda *_a: False,
        lambda: None,
        videos_dir=tmp_path,
    )

    joined = "\n".join(rendered_text)
    assert "Advanced Maintenance" in expanders
    assert "custom_violation_yolo26s" in joined or "0.7764" in joined
    assert "custom_indian_plate_ocr" in joined or "42.66%" in joined
    assert "VTPAI03" not in joined
    assert "0.930" not in joined
