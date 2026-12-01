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
