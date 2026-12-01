"""Tests for SQLite WAL persistence, audit trail, repeat-offender lookup, retention, and ZIP bundles."""

import json
import threading
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app.db.database import (
    EVENT_ID_LOCK,
    create_db_engine,
    create_evidence_zip,
    create_violation_with_evidence,
    delete_violation,
    delete_violations,
    export_violations_df,
    get_dashboard_stats,
    get_evaluation_metrics,
    get_repeat_offender_counts,
    get_session,
    get_violation_detail,
    init_db,
    list_processing_runs,
    list_violations,
    next_event_id,
    purge_old_evidence,
    reset_all_records,
    submit_verification,
    upsert_camera,
    upsert_vehicle,
)
from app.db.models import ProcessingRun


@pytest.fixture()
def db_ctx(tmp_path: Path):
    db_file = tmp_path / "test_traffic.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    init_db(engine)
    yield engine, tmp_path
    engine.dispose()


def test_sqlite_wal_and_crud_flow(db_ctx):
    engine, tmp_path = db_ctx
    img = tmp_path / "evidence.jpg"
    img.write_bytes(b"fake-jpg")

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Main Junction", "MG Road", "sample.mp4")
        upsert_vehicle(s, "BIKE_001", "Motorcycle", "MH10AB1234", "run_1")
        v = create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH10AB1234",
            ocr_confidence=0.91,
            confidence_score=0.94,
            camera_id="CAM_01",
            image_path=str(img),
            rider_count=1,
        )
        assert v.event_id == "EVT_0001"
        assert v.verification_status == "Pending Review"

    with get_session(engine) as s:
        rows = list_violations(s, violation_type="No Helmet", camera_id="CAM_01")
        assert len(rows) == 1
        assert rows[0]["registration_number"] == "MH10AB1234"
        detail = get_violation_detail(s, "EVT_0001")
        assert detail is not None
        assert detail["evidence"]["image_path"] == str(img)


def test_verification_audit_trail_and_sharp_edges(db_ctx):
    engine, tmp_path = db_ctx
    img = tmp_path / "ev.jpg"
    img.write_bytes(b"img")

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1", "Loc 1", "vid.mp4")
        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="Not Recognized",
            ocr_confidence=0.0,
            confidence_score=0.88,
            camera_id="CAM_01",
            image_path=str(img),
        )
        with pytest.raises(ValueError, match="Invalid reviewer_status"):
            submit_verification(s, "EVT_0001", "Issued Fine")

        submit_verification(
            s,
            "EVT_0001",
            "Approved",
            reviewer_notes="Clear view of rider without helmet",
            corrected_plate="KA01AB1234",
        )
        submit_verification(
            s,
            "EVT_0001",
            "Rejected",
            reviewer_notes="Second review overturned",
        )
        submit_verification(
            s,
            "EVT_0001",
            "Plate Unreadable",
            reviewer_notes="Blurry plate",
            corrected_plate="SHOULD_BE_IGNORED",
        )

        detail = get_violation_detail(s, "EVT_0001")
        assert detail["violation"]["verification_status"] == "Plate Unreadable"
        assert detail["violation"]["registration_number"] == "Not Recognized"
        assert len(detail["verifications"]) == 3
        assert detail["verifications"][0]["reviewer_status"] == "Approved"
        assert detail["verifications"][1]["reviewer_status"] == "Rejected"
        assert detail["verifications"][2]["reviewer_status"] == "Plate Unreadable"


def test_repeat_offender_counts_exclude_not_recognized(db_ctx):
    engine, tmp_path = db_ctx
    img = tmp_path / "ev.jpg"
    img.write_bytes(b"img")

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1", "Loc 1", "vid.mp4")
        for idx, plate in enumerate(["MH12CD5678", "MH12CD5678", "Not Recognized", "Not Recognized", "DL01XY9999"]):
            create_violation_with_evidence(
                s,
                vehicle_id=f"BIKE_{idx:03d}",
                vehicle_type="Motorcycle",
                violation_type="No Helmet",
                registration_number=plate,
                ocr_confidence=0.8 if plate != "Not Recognized" else 0.0,
                confidence_score=0.9,
                camera_id="CAM_01",
                image_path=str(img),
            )

        repeats = get_repeat_offender_counts(s)
        assert repeats == {"MH12CD5678": 2}


def test_dashboard_stats_evaluation_and_export_df(db_ctx):
    engine, tmp_path = db_ctx
    img = tmp_path / "ev.jpg"
    img.write_bytes(b"img")

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1", "Loc 1", "vid.mp4")
        upsert_vehicle(s, "BIKE_001", "Motorcycle", "MH10AB1234", "run_1")
        upsert_vehicle(s, "CAR_001", "Car", "Not Recognized", "run_1")
        # Same bike in another video should not crash unique constraint
        upsert_vehicle(s, "BIKE_001", "Motorcycle", "MH10AB1234", "run_2")

        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH10AB1234",
            ocr_confidence=0.9,
            confidence_score=0.92,
            camera_id="CAM_01",
            image_path=str(img),
        )
        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_002",
            vehicle_type="Motorcycle",
            violation_type="Triple Riding",
            registration_number="Not Recognized",
            ocr_confidence=0.0,
            confidence_score=0.85,
            camera_id="CAM_01",
            image_path=str(img),
            rider_count=3,
        )
        submit_verification(s, "EVT_0001", "Approved")

        run = ProcessingRun(
            video_name="test.mp4",
            camera_id="CAM_01",
            status="completed",
            progress=1.0,
            total_frames=100,
            processed_frames=100,
            processing_fps=12.5,
            duration_sec=8.0,
            total_vehicles=5,
            total_motorcycles=3,
            total_violations=2,
            plates_recognized=1,
            avg_ocr_latency_ms=42.0,
        )
        s.add(run)

        stats = get_dashboard_stats(s)
        assert stats["total_vehicles"] == 3
        assert stats["total_motorcycles"] == 2
        assert stats["unique_vehicles"] == 3
        assert stats["total_violations"] == 2
        assert stats["no_helmet_count"] == 1
        assert stats["triple_riding_count"] == 1
        assert stats["pending_verification"] == 1

        metrics = get_evaluation_metrics(s)
        assert metrics["verified_precision"] == 1.0
        assert metrics["plate_recognition_rate"] == 0.5
        assert metrics["unreadable_rate"] == 0.5
        assert metrics["avg_processing_fps"] == 12.5

        df = export_violations_df(s)
        assert len(df) == 2
        assert set(df["event_id"]) == {"EVT_0001", "EVT_0002"}
        assert "image_path" not in df.columns


def test_evidence_zip_and_retention_purge_safety(db_ctx):
    engine, tmp_path = db_ctx
    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir()
    img = ev_dir / "EVT_0001.jpg"
    img.write_bytes(b"jpeg-bytes")
    plate = ev_dir / "EVT_0001_plate.jpg"
    plate.write_bytes(b"plate-bytes")

    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-leak")

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1", "Loc 1", "vid.mp4")
        v_old = create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH10AB1234",
            ocr_confidence=0.9,
            confidence_score=0.9,
            camera_id="CAM_01",
            image_path=str(img),
            number_plate_crop=str(plate),
            timestamp=datetime.now(UTC) - timedelta(days=45),
        )
        # Second violation referencing an outside file to ensure path-traversal/outside-root files are skipped
        v_outside = create_violation_with_evidence(
            s,
            vehicle_id="BIKE_002",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="Not Recognized",
            ocr_confidence=0.0,
            confidence_score=0.8,
            camera_id="CAM_01",
            image_path=str(outside),
        )

        zip_bytes = create_evidence_zip(s, v_old.event_id, allowed_root=ev_dir)
        with zipfile.ZipFile(zip_bytes, "r") as zf:
            names = set(zf.namelist())
            assert "metadata.json" in names
            assert "EVT_0001.jpg" in names
            assert "EVT_0001_plate.jpg" in names
            meta = json.loads(zf.read("metadata.json"))
            assert meta["violation"]["event_id"] == v_old.event_id
            assert meta["evidence"]["image_path"] == "EVT_0001.jpg"
            assert meta["evidence"]["number_plate_crop"] == "EVT_0001_plate.jpg"
            assert meta["evidence"]["image_sha256"] is not None
            assert len(meta["evidence"]["image_sha256"]) == 64

        # Outside-root file must NOT be included in ZIP
        zip_outside = create_evidence_zip(s, v_outside.event_id, allowed_root=ev_dir)
        with zipfile.ZipFile(zip_outside, "r") as zf:
            assert "secret.txt" not in zf.namelist()

        # Sharp edge: retention_days <= 0 must raise ValueError
        with pytest.raises(ValueError, match="retention_days"):
            purge_old_evidence(s, retention_days=0, allowed_root=ev_dir)

        purged = purge_old_evidence(s, retention_days=30, allowed_root=ev_dir)
        assert purged == 1
        assert not img.exists()
        assert not plate.exists()
        assert outside.exists()
        assert len(list_violations(s)) == 1


def test_next_event_id_past_9999_and_concurrent_lock(db_ctx):
    engine, tmp_path = db_ctx
    img = tmp_path / "ev.jpg"
    img.write_bytes(b"img")

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1", "Loc 1", "vid.mp4")
        create_violation_with_evidence(
            s,
            event_id="EVT_9999",
            vehicle_id="BIKE_9999",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            confidence_score=0.9,
            camera_id="CAM_01",
            image_path=str(img),
        )
        assert next_event_id(s) == "EVT_10000"
        create_violation_with_evidence(
            s,
            event_id="EVT_10000",
            vehicle_id="BIKE_10000",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            confidence_score=0.9,
            camera_id="CAM_01",
            image_path=str(img),
        )
        assert next_event_id(s) == "EVT_10001"

    created_ids: list[str] = []
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            with EVENT_ID_LOCK, get_session(engine) as s:
                eid = next_event_id(s)
                create_violation_with_evidence(
                    s,
                    event_id=eid,
                    vehicle_id=f"BIKE_T_{idx}",
                    vehicle_type="Motorcycle",
                    violation_type="No Helmet",
                    confidence_score=0.9,
                    camera_id="CAM_01",
                    image_path=str(img),
                )
                created_ids.append(eid)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(set(created_ids)) == 6
    assert "EVT_10006" in created_ids


def test_delete_violation_runs_and_reset_containment(db_ctx):
    engine, tmp_path = db_ctx
    ev_dir = tmp_path / "evidence"
    vid_dir = tmp_path / "videos"
    ev_dir.mkdir()
    vid_dir.mkdir()

    img1 = ev_dir / "EVT_0001.jpg"
    img2 = ev_dir / "EVT_0002.jpg"
    out_vid = vid_dir / "annotated_run_1.mp4"
    outside = tmp_path / "keep_me.txt"
    for f in (img1, img2, out_vid):
        f.write_bytes(b"data")
    outside.write_text("protected")

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1", "Loc 1", "vid.mp4")
        upsert_vehicle(s, "BIKE_001", "Motorcycle", "MH10AB1234", "run_1")
        run = ProcessingRun(
            video_name="test.mp4",
            camera_id="CAM_01",
            status="completed",
            output_video_path=str(out_vid),
        )
        s.add(run)
        s.flush()
        run_id = run.id

        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH10AB1234",
            confidence_score=0.9,
            camera_id="CAM_01",
            image_path=str(img1),
            run_id=run_id,
        )
        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_002",
            vehicle_type="Motorcycle",
            violation_type="Triple Riding",
            confidence_score=0.85,
            camera_id="CAM_01",
            image_path=str(img2),
            raw_image_path=str(outside),
            run_id=run_id,
        )
        submit_verification(s, "EVT_0001", "Approved", reviewer_notes="ok")

        assert delete_violation(s, "EVT_0001", allowed_root=ev_dir) is True
        assert delete_violation(s, "EVT_9999", allowed_root=tmp_path) is False
        assert not img1.exists()
        assert get_violation_detail(s, "EVT_0001") is None

        runs = list_processing_runs(s)
        assert len(runs) == 1
        assert runs[0]["run_id"] == run_id
        assert runs[0]["video_name"] == "test.mp4"

        assert delete_violations(s, event_ids=["EVT_0002"], allowed_root=ev_dir) == 1
        assert not img2.exists()
        assert outside.exists()
        assert out_vid.exists()

        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_003",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            confidence_score=0.8,
            camera_id="CAM_01",
            image_path=str(img1),
        )
        summary = reset_all_records(s, allowed_root=tmp_path)
        assert summary["violations"] == 1
        assert summary["runs"] == 1
        assert summary["vehicles"] == 1
        assert not out_vid.exists()
        assert outside.exists()
        assert list_violations(s) == []
        assert get_dashboard_stats(s)["total_vehicles"] == 0


def test_resolve_duplicate_violation_keeps_most_accurate_only(tmp_path: Path):
    from app.db.database import resolve_duplicate_violation

    ev_dir = tmp_path / "evidence"
    ev_dir.mkdir()
    img_low = ev_dir / "low.jpg"
    img_high = ev_dir / "high.jpg"
    img_low.write_bytes(b"low")
    img_high.write_bytes(b"high")

    engine = create_db_engine(f"sqlite:///{tmp_path / 'dedup.db'}")
    init_db(engine)

    with get_session(engine) as s:
        # 1st run: 0.72 confidence, no plate
        _, should_insert = resolve_duplicate_violation(
            s,
            source_hash="hash_photo_1",
            vehicle_id="BIKE_001",
            violation_type="No Helmet",
            confidence_score=0.72,
            ocr_confidence=0.0,
            registration_number="Not Recognized",
            allowed_root=tmp_path,
        )
        assert should_insert is True
        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="Not Recognized",
            ocr_confidence=0.0,
            confidence_score=0.72,
            camera_id="CAM_01",
            image_path=str(img_low),
            source_hash="hash_photo_1",
        )

        # 2nd run: lower/equal confidence -> skipped
        existing, should_insert = resolve_duplicate_violation(
            s,
            source_hash="hash_photo_1",
            vehicle_id="BIKE_001",
            violation_type="No Helmet",
            confidence_score=0.65,
            ocr_confidence=0.0,
            registration_number="Not Recognized",
            allowed_root=tmp_path,
        )
        assert should_insert is False
        assert existing is not None
        assert existing.confidence_score == 0.72

        # 3rd run: higher accuracy (0.91 + plate) -> old duplicate & file deleted, new inserted
        existing, should_insert = resolve_duplicate_violation(
            s,
            source_hash="hash_photo_1",
            vehicle_id="BIKE_001",
            violation_type="No Helmet",
            confidence_score=0.91,
            ocr_confidence=0.88,
            registration_number="MH12AB1234",
            allowed_root=tmp_path,
        )
        assert should_insert is True
        assert existing is None
        assert not img_low.exists()
        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH12AB1234",
            ocr_confidence=0.88,
            confidence_score=0.91,
            camera_id="CAM_01",
            image_path=str(img_high),
            source_hash="hash_photo_1",
        )

        rows = list_violations(s)
        assert len(rows) == 1
        assert rows[0]["confidence_score"] == 0.91
        assert rows[0]["registration_number"] == "MH12AB1234"
        assert img_high.exists()

        # 4th run: DIFFERENT source_hash (cross-day / different video) with SAME plate + violation -> NOT deduplicated (repeat offender!)
        img_other = ev_dir / "other.jpg"
        img_other.write_bytes(b"other")
        existing, should_insert = resolve_duplicate_violation(
            s,
            source_hash="hash_other_video",
            vehicle_id="BIKE_099",
            violation_type="No Helmet",
            confidence_score=0.95,
            ocr_confidence=0.92,
            registration_number="mh12ab1234",
            allowed_root=tmp_path,
        )
        assert should_insert is True
        assert existing is None
        assert img_high.exists()
        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_099",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="MH12AB1234",
            ocr_confidence=0.92,
            confidence_score=0.95,
            camera_id="CAM_01",
            image_path=str(img_other),
            source_hash="hash_other_video",
        )
        rows = list_violations(s)
        assert len(rows) == 2
        assert get_repeat_offender_counts(s) == {"MH12AB1234": 2}

        # 5th run: Approved record with same (source_hash, vehicle_id, violation_type) is NEVER overwritten/deleted
        submit_verification(s, rows[0]["event_id"], "Approved", reviewer_name="Officer Rao")
        existing_app, should_insert_app = resolve_duplicate_violation(
            s,
            source_hash="hash_other_video",
            vehicle_id="BIKE_099",
            violation_type="No Helmet",
            confidence_score=0.99,
            ocr_confidence=0.99,
            registration_number="MH12AB1234",
            allowed_root=tmp_path,
        )
        assert should_insert_app is False
        assert existing_app is not None
        assert existing_app.verification_status == "Approved"
        assert img_other.exists()


def test_sqlite_pragmas_session_cache_migration_csv_and_interrupted_runs(tmp_path: Path):
    import hashlib
    import sqlite3

    from app.db.database import (
        get_session_factory,
        mark_interrupted_runs,
        sanitize_csv_cell,
        sanitize_dataframe_for_csv,
    )

    # Legacy SQLite DB missing new columns
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE cameras (camera_id VARCHAR(64) PRIMARY KEY, camera_name VARCHAR(128), location VARCHAR(256), video_source VARCHAR(512), created_at DATETIME);
        CREATE TABLE processing_runs (id INTEGER PRIMARY KEY AUTOINCREMENT, video_name VARCHAR(256), camera_id VARCHAR(64), status VARCHAR(32), progress FLOAT, total_frames INTEGER, processed_frames INTEGER, processing_fps FLOAT, duration_sec FLOAT, total_vehicles INTEGER, total_motorcycles INTEGER, total_violations INTEGER, plates_recognized INTEGER, avg_ocr_latency_ms FLOAT, output_video_path VARCHAR(512), error_message TEXT, started_at DATETIME, finished_at DATETIME);
        CREATE TABLE violations (event_id VARCHAR(32) PRIMARY KEY, vehicle_id VARCHAR(64), vehicle_type VARCHAR(64), violation_type VARCHAR(64), registration_number VARCHAR(32), ocr_confidence FLOAT, rider_count INTEGER, timestamp DATETIME, confidence_score FLOAT, camera_id VARCHAR(64), run_id INTEGER, verification_status VARCHAR(32), created_at DATETIME);
        CREATE TABLE evidence (evidence_id INTEGER PRIMARY KEY AUTOINCREMENT, event_id VARCHAR(32) UNIQUE, image_path VARCHAR(512), raw_image_path VARCHAR(512), video_path VARCHAR(512), number_plate_crop VARCHAR(512), created_at DATETIME);
        CREATE TABLE verifications (verification_id INTEGER PRIMARY KEY AUTOINCREMENT, event_id VARCHAR(32), reviewer_status VARCHAR(32), corrected_plate VARCHAR(32), reviewer_notes TEXT, reviewed_at DATETIME);
        """
    )
    conn.close()

    engine = create_db_engine(f"sqlite:///{legacy_db}")
    init_db(engine)

    # Verify busy_timeout=5000 and cached sessionmaker
    with engine.connect() as c:
        busy = c.exec_driver_sql("PRAGMA busy_timeout;").scalar()
        assert busy == 5000
    assert get_session_factory(engine) is get_session_factory(engine)

    img = tmp_path / "ev.jpg"
    img.write_bytes(b"forensic-bytes")
    expected_sha = hashlib.sha256(b"forensic-bytes").hexdigest()

    with get_session(engine) as s:
        upsert_camera(s, "CAM_01", "Cam 1")
        r1 = ProcessingRun(video_name="a.mp4", camera_id="CAM_01", status="running")
        r2 = ProcessingRun(video_name="b.mp4", camera_id="CAM_01", status="completed")
        s.add_all([r1, r2])
        s.flush()

        create_violation_with_evidence(
            s,
            vehicle_id="BIKE_001",
            vehicle_type="Motorcycle",
            violation_type="No Helmet",
            registration_number="=CMD|'/C calc'!A0",
            confidence_score=0.9,
            camera_id="CAM_01",
            image_path=str(img),
        )
        submit_verification(s, "EVT_0001", "Approved", reviewer_name="Inspector Meera")
        detail = get_violation_detail(s, "EVT_0001")
        assert detail["evidence"]["image_sha256"] == expected_sha
        assert detail["verifications"][0]["reviewer_name"] == "Inspector Meera"

        interrupted_cnt = mark_interrupted_runs(s)
        assert interrupted_cnt == 1
        assert r1.status == "interrupted"
        assert r2.status == "completed"

        df = export_violations_df(s)
        safe_df = sanitize_dataframe_for_csv(df)
        assert safe_df.iloc[0]["registration_number"] == "'=CMD|'/C calc'!A0"

    for dangerous in ("=SUM(A1)", "+1+1", "-cmd", "@SUM", "\tcmd", "\rcmd"):
        assert sanitize_csv_cell(dangerous).startswith("'")
    assert sanitize_csv_cell("MH10AB1234") == "MH10AB1234"
    engine.dispose()
