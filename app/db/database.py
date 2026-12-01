"""SQLite WAL database engine, CRUD helpers, audit trail, retention, and export utilities."""

import copy
import hashlib
import json
import threading
import weakref
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, create_engine, delete, event, func, select
from sqlalchemy.orm import Session, joinedload, sessionmaker

from app.config import DATA_DIR, DATABASE_URL
from app.db.models import (
    Base,
    Camera,
    Evidence,
    ProcessingRun,
    Vehicle,
    Verification,
    Violation,
    utcnow_naive,
)

VALID_REVIEWER_STATUSES = frozenset(
    {"Pending Review", "Approved", "Rejected", "Plate Unreadable"}
)
UNRECOGNIZED_PLATES = frozenset({"", "Not Recognized", "Unreadable"})

_DEFAULT_ENGINE: Engine | None = None
_ENGINE_LOCK = threading.Lock()
_SESSION_FACTORIES: weakref.WeakKeyDictionary[Engine, sessionmaker] = weakref.WeakKeyDictionary()
EVENT_ID_LOCK = threading.RLock()
_EVENT_ID_LOCK = EVENT_ID_LOCK
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
PUBLIC_EXPORT_COLUMNS = [
    "event_id",
    "vehicle_id",
    "vehicle_type",
    "violation_type",
    "registration_number",
    "ocr_confidence",
    "rider_count",
    "timestamp",
    "confidence_score",
    "camera_id",
    "verification_status",
]


def _normalize_dt(dt: datetime | None) -> datetime:
    if dt is None:
        return utcnow_naive()
    if dt.tzinfo is not None:
        return dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _is_within_root(file_path: Path, allowed_root: Path) -> bool:
    try:
        file_path.resolve().relative_to(allowed_root.resolve())
        return True
    except ValueError:
        return False


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula-injection payloads on CSV export."""
    if not isinstance(value, str) or not value:
        return value
    stripped = value.lstrip(" ")
    if value[0] in _CSV_FORMULA_PREFIXES or (stripped and stripped[0] in _CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with string cells neutralized against CSV formula injection."""
    safe = df.copy()
    for col in safe.columns:
        if safe[col].dtype == object or pd.api.types.is_string_dtype(safe[col]):
            safe[col] = safe[col].map(sanitize_csv_cell)
    return safe


def _compute_file_sha256(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def create_db_engine(db_url: str = DATABASE_URL) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite WAL concurrency when applicable."""
    is_sqlite = db_url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}
    engine = create_engine(db_url, connect_args=connect_args, future=True)
    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _conn_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA busy_timeout=5000;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return engine


def get_default_engine() -> Engine:
    global _DEFAULT_ENGINE
    with _ENGINE_LOCK:
        if _DEFAULT_ENGINE is None:
            _DEFAULT_ENGINE = create_db_engine(DATABASE_URL)
            init_db(_DEFAULT_ENGINE)
        return _DEFAULT_ENGINE


def _ensure_sqlite_columns(conn, table: str, migrations: dict[str, str]) -> None:
    cols = {row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({table})").fetchall()}
    for col_name, ddl in migrations.items():
        if col_name not in cols:
            conn.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {col_name} {ddl}")


def init_db(engine: Engine | None = None) -> None:
    target = engine or get_default_engine()
    Base.metadata.create_all(bind=target)
    if target.dialect.name == "sqlite":
        with target.begin() as conn:
            _ensure_sqlite_columns(conn, "violations", {"source_hash": "VARCHAR(64)"})
            conn.exec_driver_sql(
                "CREATE INDEX IF NOT EXISTS ix_violations_source_hash ON violations (source_hash)"
            )
            _ensure_sqlite_columns(
                conn,
                "evidence",
                {
                    "image_sha256": "VARCHAR(64)",
                    "raw_image_sha256": "VARCHAR(64)",
                    "video_sha256": "VARCHAR(64)",
                },
            )
            _ensure_sqlite_columns(
                conn,
                "verifications",
                {"reviewer_name": "VARCHAR(128) DEFAULT 'Operator'"},
            )


def get_session_factory(engine: Engine | None = None) -> sessionmaker:
    """Return a cached sessionmaker bound to the target SQLAlchemy engine."""
    target = engine or get_default_engine()
    with _ENGINE_LOCK:
        factory = _SESSION_FACTORIES.get(target)
        if factory is None:
            factory = sessionmaker(bind=target, expire_on_commit=False)
            _SESSION_FACTORIES[target] = factory
        return factory


@contextmanager
def get_session(engine: Engine | None = None) -> Iterator[Session]:
    factory = get_session_factory(engine)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def upsert_camera(
    session: Session,
    camera_id: str,
    camera_name: str,
    location: str = "",
    video_source: str = "",
) -> Camera:
    cam = session.get(Camera, camera_id)
    if cam is None:
        cam = Camera(
            camera_id=camera_id,
            camera_name=camera_name,
            location=location,
            video_source=video_source,
        )
        session.add(cam)
    else:
        cam.camera_name = camera_name
        cam.location = location
        if video_source:
            cam.video_source = video_source
    session.flush()
    return cam


def upsert_vehicle(
    session: Session,
    vehicle_id: str,
    vehicle_type: str,
    registration_number: str = "Not Recognized",
    source_video_id: str = "default",
    detected_at: datetime | None = None,
) -> Vehicle:
    ts = _normalize_dt(detected_at)
    stmt = select(Vehicle).where(
        Vehicle.source_video_id == source_video_id, Vehicle.vehicle_id == vehicle_id
    )
    vehicle = session.scalar(stmt)
    if vehicle is None:
        vehicle = Vehicle(
            vehicle_id=vehicle_id,
            vehicle_type=vehicle_type,
            registration_number=registration_number or "Not Recognized",
            first_detected_at=ts,
            last_detected_at=ts,
            source_video_id=source_video_id,
        )
        session.add(vehicle)
    else:
        vehicle.last_detected_at = ts
        if registration_number and registration_number not in UNRECOGNIZED_PLATES:
            vehicle.registration_number = registration_number
    session.flush()
    return vehicle


def next_event_id(session: Session) -> str:
    max_eid = session.scalar(
        select(Violation.event_id)
        .where(Violation.event_id.like("EVT_%"))
        .order_by(func.length(Violation.event_id).desc(), Violation.event_id.desc())
        .limit(1)
    )
    max_num = 0
    if max_eid and max_eid.startswith("EVT_") and max_eid[4:].isdigit():
        max_num = int(max_eid[4:])
    return f"EVT_{max_num + 1:04d}"


def create_violation_with_evidence(
    session: Session,
    *,
    vehicle_id: str,
    vehicle_type: str,
    violation_type: str,
    registration_number: str = "Not Recognized",
    ocr_confidence: float = 0.0,
    confidence_score: float,
    camera_id: str,
    image_path: str,
    raw_image_path: str | None = None,
    video_path: str | None = None,
    number_plate_crop: str | None = None,
    image_sha256: str | None = None,
    raw_image_sha256: str | None = None,
    video_sha256: str | None = None,
    rider_count: int | None = None,
    run_id: int | None = None,
    source_hash: str | None = None,
    timestamp: datetime | None = None,
    event_id: str | None = None,
) -> Violation:
    if session.get(Camera, camera_id) is None:
        upsert_camera(session, camera_id, camera_id)

    with _EVENT_ID_LOCK:
        chosen_id = event_id or next_event_id(session)
        violation = Violation(
            event_id=chosen_id,
            vehicle_id=vehicle_id,
            vehicle_type=vehicle_type,
            violation_type=violation_type,
            registration_number=registration_number or "Not Recognized",
            ocr_confidence=float(ocr_confidence),
            rider_count=rider_count,
            timestamp=_normalize_dt(timestamp),
            confidence_score=float(confidence_score),
            camera_id=camera_id,
            run_id=run_id,
            source_hash=source_hash,
            verification_status="Pending Review",
        )
        session.add(violation)
        session.flush()

    evidence = Evidence(
        event_id=chosen_id,
        image_path=image_path,
        raw_image_path=raw_image_path,
        video_path=video_path,
        number_plate_crop=number_plate_crop,
        image_sha256=image_sha256 or _compute_file_sha256(image_path),
        raw_image_sha256=raw_image_sha256 or _compute_file_sha256(raw_image_path),
        video_sha256=video_sha256 or _compute_file_sha256(video_path),
    )
    session.add(evidence)
    session.flush()
    return violation


def _build_violations_query(
    *,
    violation_type: str | None = None,
    verification_status: str | None = None,
    camera_id: str | None = None,
    registration_number: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
):
    stmt = (
        select(Violation)
        .options(joinedload(Violation.evidence))
        .order_by(Violation.timestamp.desc(), Violation.event_id.desc())
    )
    if violation_type and violation_type != "All":
        stmt = stmt.where(Violation.violation_type == violation_type)
    if verification_status and verification_status != "All":
        stmt = stmt.where(Violation.verification_status == verification_status)
    if camera_id and camera_id != "All":
        stmt = stmt.where(Violation.camera_id == camera_id)
    if registration_number:
        escaped = (
            registration_number.strip()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        stmt = stmt.where(Violation.registration_number.ilike(f"%{escaped}%", escape="\\"))
    if date_from is not None:
        stmt = stmt.where(Violation.timestamp >= _normalize_dt(date_from))
    if date_to is not None:
        stmt = stmt.where(Violation.timestamp <= _normalize_dt(date_to))
    return stmt


def list_violations(
    session: Session,
    *,
    violation_type: str | None = None,
    verification_status: str | None = None,
    camera_id: str | None = None,
    registration_number: str | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
) -> list[dict]:
    stmt = _build_violations_query(
        violation_type=violation_type,
        verification_status=verification_status,
        camera_id=camera_id,
        registration_number=registration_number,
        date_from=date_from,
        date_to=date_to,
    )
    rows = session.scalars(stmt).unique().all()
    return [
        {
            "event_id": r.event_id,
            "vehicle_id": r.vehicle_id,
            "vehicle_type": r.vehicle_type,
            "violation_type": r.violation_type,
            "registration_number": r.registration_number,
            "ocr_confidence": round(r.ocr_confidence, 3),
            "rider_count": r.rider_count,
            "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "confidence_score": round(r.confidence_score, 3),
            "camera_id": r.camera_id,
            "verification_status": r.verification_status,
            "image_path": r.evidence.image_path if r.evidence else None,
            "raw_image_path": r.evidence.raw_image_path if r.evidence else None,
            "video_path": r.evidence.video_path if r.evidence else None,
            "number_plate_crop": r.evidence.number_plate_crop if r.evidence else None,
        }
        for r in rows
    ]


def get_violation_detail(session: Session, event_id: str) -> dict | None:
    stmt = (
        select(Violation)
        .options(joinedload(Violation.evidence), joinedload(Violation.verifications))
        .where(Violation.event_id == event_id)
    )
    v = session.scalar(stmt)
    if v is None:
        return None
    return {
        "violation": {
            "event_id": v.event_id,
            "vehicle_id": v.vehicle_id,
            "vehicle_type": v.vehicle_type,
            "violation_type": v.violation_type,
            "registration_number": v.registration_number,
            "ocr_confidence": v.ocr_confidence,
            "rider_count": v.rider_count,
            "timestamp": v.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "confidence_score": v.confidence_score,
            "camera_id": v.camera_id,
            "verification_status": v.verification_status,
        },
        "evidence": {
            "image_path": v.evidence.image_path,
            "raw_image_path": v.evidence.raw_image_path,
            "video_path": v.evidence.video_path,
            "number_plate_crop": v.evidence.number_plate_crop,
            "image_sha256": v.evidence.image_sha256,
            "raw_image_sha256": v.evidence.raw_image_sha256,
            "video_sha256": v.evidence.video_sha256,
        }
        if v.evidence
        else None,
        "verifications": [
            {
                "verification_id": ver.verification_id,
                "reviewer_status": ver.reviewer_status,
                "reviewer_name": ver.reviewer_name,
                "corrected_plate": ver.corrected_plate,
                "reviewer_notes": ver.reviewer_notes,
                "reviewed_at": ver.reviewed_at.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for ver in v.verifications
        ],
    }


def submit_verification(
    session: Session,
    event_id: str,
    reviewer_status: str,
    reviewer_notes: str = "",
    corrected_plate: str | None = None,
    reviewer_name: str = "Operator",
) -> Verification:
    if reviewer_status not in VALID_REVIEWER_STATUSES:
        raise ValueError(
            f"Invalid reviewer_status '{reviewer_status}'. Must be one of {sorted(VALID_REVIEWER_STATUSES)}."
        )
    violation = session.get(Violation, event_id)
    if violation is None:
        raise ValueError(f"Violation '{event_id}' not found.")

    if reviewer_status == "Plate Unreadable":
        cleaned_plate = None
        violation.registration_number = "Not Recognized"
    else:
        cleaned_plate = corrected_plate.strip().upper() if corrected_plate else None
        if cleaned_plate:
            violation.registration_number = cleaned_plate

    violation.verification_status = reviewer_status
    entry = Verification(
        event_id=event_id,
        reviewer_status=reviewer_status,
        reviewer_name=(reviewer_name or "Operator").strip() or "Operator",
        corrected_plate=cleaned_plate,
        reviewer_notes=reviewer_notes.strip(),
    )
    session.add(entry)
    session.flush()
    return entry


def get_repeat_offender_counts(session: Session, min_count: int = 2) -> dict[str, int]:
    stmt = (
        select(Violation.registration_number, func.count(Violation.event_id))
        .where(Violation.registration_number.notin_(UNRECOGNIZED_PLATES))
        .group_by(Violation.registration_number)
        .having(func.count(Violation.event_id) >= min_count)
    )
    return {plate: int(count) for plate, count in session.execute(stmt).all()}


def get_dashboard_stats(session: Session) -> dict:
    total_vehicles = session.scalar(select(func.count(Vehicle.id))) or 0
    total_motorcycles = (
        session.scalar(
            select(func.count(Vehicle.id)).where(Vehicle.vehicle_type == "Motorcycle")
        )
        or 0
    )
    distinct_vehicle_pairs = (
        select(Vehicle.source_video_id, Vehicle.vehicle_id).distinct().subquery()
    )
    unique_vehicles = session.scalar(select(func.count()).select_from(distinct_vehicle_pairs)) or 0

    type_rows = session.execute(
        select(Violation.violation_type, func.count(Violation.event_id)).group_by(
            Violation.violation_type
        )
    ).all()
    by_type = {v_type: int(cnt) for v_type, cnt in type_rows}
    total_violations = sum(by_type.values())
    no_helmet = by_type.get("No Helmet", 0)
    triple_riding = by_type.get("Triple Riding", 0)
    other = total_violations - no_helmet - triple_riding

    pending = (
        session.scalar(
            select(func.count(Violation.event_id)).where(
                Violation.verification_status == "Pending Review"
            )
        )
        or 0
    )
    return {
        "total_vehicles": int(total_vehicles),
        "total_motorcycles": int(total_motorcycles),
        "unique_vehicles": int(unique_vehicles),
        "total_violations": int(total_violations),
        "no_helmet_count": int(no_helmet),
        "triple_riding_count": int(triple_riding),
        "other_violations_count": int(other),
        "pending_verification": int(pending),
        "by_type": by_type,
    }


def get_evaluation_metrics(session: Session) -> dict:
    total_violations = session.scalar(select(func.count(Violation.event_id))) or 0
    approved = (
        session.scalar(
            select(func.count(Violation.event_id)).where(
                Violation.verification_status == "Approved"
            )
        )
        or 0
    )
    rejected = (
        session.scalar(
            select(func.count(Violation.event_id)).where(
                Violation.verification_status == "Rejected"
            )
        )
        or 0
    )
    reviewed = approved + rejected
    verified_precision = (approved / reviewed) if reviewed > 0 else None

    recognized = (
        session.scalar(
            select(func.count(Violation.event_id)).where(
                Violation.registration_number.notin_(UNRECOGNIZED_PLATES)
            )
        )
        or 0
    )
    plate_recognition_rate = (
        (recognized / total_violations) if total_violations > 0 else 0.0
    )
    unreadable_rate = (
        ((total_violations - recognized) / total_violations)
        if total_violations > 0
        else 0.0
    )

    completed_runs = session.scalars(
        select(ProcessingRun).where(ProcessingRun.status == "completed")
    ).all()
    avg_fps = (
        sum(r.processing_fps for r in completed_runs) / len(completed_runs)
        if completed_runs
        else 0.0
    )
    avg_ocr_ms = (
        sum(r.avg_ocr_latency_ms for r in completed_runs) / len(completed_runs)
        if completed_runs
        else 0.0
    )

    return {
        "total_violations": int(total_violations),
        "approved": int(approved),
        "rejected": int(rejected),
        "verified_precision": verified_precision,
        "plate_recognition_rate": plate_recognition_rate,
        "unreadable_rate": unreadable_rate,
        "avg_processing_fps": round(avg_fps, 2),
        "avg_ocr_latency_ms": round(avg_ocr_ms, 2),
        "completed_runs": len(completed_runs),
    }


def export_violations_df(session: Session, **filters) -> pd.DataFrame:
    rows = list_violations(session, **filters)
    if not rows:
        return pd.DataFrame(columns=PUBLIC_EXPORT_COLUMNS)
    return pd.DataFrame(rows)[PUBLIC_EXPORT_COLUMNS]


def create_evidence_zip(
    session: Session, event_id: str, allowed_root: Path | None = None
) -> BytesIO:
    detail = get_violation_detail(session, event_id)
    if detail is None:
        raise ValueError(f"Violation '{event_id}' not found.")

    root = (allowed_root or DATA_DIR).resolve()
    zip_detail = copy.deepcopy(detail)
    ev_meta = zip_detail.get("evidence")
    if isinstance(ev_meta, dict):
        for key in ("image_path", "raw_image_path", "video_path", "number_plate_crop"):
            if ev_meta.get(key):
                ev_meta[key] = Path(ev_meta[key]).name

    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps(zip_detail, indent=2))
        ev = detail.get("evidence") or {}
        for key in ("image_path", "raw_image_path", "video_path", "number_plate_crop"):
            raw_path = ev.get(key)
            if not raw_path:
                continue
            p = Path(raw_path)
            if p.is_file() and _is_within_root(p, root):
                zf.write(p, arcname=p.name)
    buf.seek(0)
    return buf


def _delete_violation_obj(session: Session, violation: Violation, root: Path) -> None:
    if violation.evidence:
        for attr in ("image_path", "raw_image_path", "video_path", "number_plate_crop"):
            raw_path = getattr(violation.evidence, attr)
            if raw_path:
                p = Path(raw_path)
                if p.is_file() and _is_within_root(p, root):
                    p.unlink(missing_ok=True)
    session.delete(violation)


def _violation_accuracy_score(
    confidence_score: float,
    registration_number: str | None,
    ocr_confidence: float,
) -> tuple[float, int, float]:
    """Rank detections by confidence, recognized plate presence, and OCR confidence."""
    has_plate = 1 if (registration_number and registration_number != "Not Recognized") else 0
    return (round(float(confidence_score), 4), has_plate, round(float(ocr_confidence), 4))


def resolve_duplicate_violation(
    session: Session,
    *,
    source_hash: str | None,
    vehicle_id: str,
    violation_type: str,
    confidence_score: float,
    ocr_confidence: float,
    registration_number: str,
    allowed_root: Path | None = None,
) -> tuple[Violation | None, bool]:
    """Ensure at most one violation exists per (source_hash, vehicle_id, violation_type).

    Cross-day/cross-source repeat offenses with the same plate are preserved, and
    human-reviewed records (verification_status != 'Pending Review') are never deleted
    or overwritten. Returns ``(existing_best, should_insert_new)``.
    """
    if not source_hash:
        return None, True

    root = (allowed_root or DATA_DIR).resolve()
    existing = list(
        session.scalars(
            select(Violation)
            .options(joinedload(Violation.evidence))
            .where(
                Violation.source_hash == source_hash,
                Violation.vehicle_id == vehicle_id,
                Violation.violation_type == violation_type,
            )
        )
        .unique()
        .all()
    )
    if not existing:
        return None, True

    reviewed = [v for v in existing if v.verification_status != "Pending Review"]
    if reviewed:
        reviewed.sort(
            key=lambda v: _violation_accuracy_score(
                v.confidence_score, v.registration_number, v.ocr_confidence
            ),
            reverse=True,
        )
        return reviewed[0], False

    existing.sort(
        key=lambda v: _violation_accuracy_score(
            v.confidence_score, v.registration_number, v.ocr_confidence
        ),
        reverse=True,
    )
    best = existing[0]
    best_score = _violation_accuracy_score(
        best.confidence_score, best.registration_number, best.ocr_confidence
    )
    new_score = _violation_accuracy_score(confidence_score, registration_number, ocr_confidence)

    if new_score > best_score:
        for dup in existing:
            _delete_violation_obj(session, dup, root)
        session.flush()
        return None, True

    for dup in existing[1:]:
        _delete_violation_obj(session, dup, root)
    session.flush()
    return best, False


def mark_interrupted_runs(session: Session) -> int:
    """Mark orphaned ProcessingRun(status='running') rows as 'interrupted' on startup."""
    orphans = session.scalars(
        select(ProcessingRun).where(ProcessingRun.status == "running")
    ).all()
    now = utcnow_naive()
    for run in orphans:
        run.status = "interrupted"
        run.finished_at = now
        if not run.error_message:
            run.error_message = "Run interrupted before completion (process restart)."
    session.flush()
    return len(orphans)


def delete_violation(
    session: Session, event_id: str, allowed_root: Path | None = None
) -> bool:
    root = (allowed_root or DATA_DIR).resolve()
    v = session.scalar(
        select(Violation)
        .options(joinedload(Violation.evidence))
        .where(Violation.event_id == event_id)
    )
    if v is None:
        return False
    _delete_violation_obj(session, v, root)
    session.flush()
    return True


def delete_violations(
    session: Session,
    event_ids: list[str] | None = None,
    allowed_root: Path | None = None,
) -> int:
    root = (allowed_root or DATA_DIR).resolve()
    stmt = select(Violation).options(joinedload(Violation.evidence))
    if event_ids is not None:
        if not event_ids:
            return 0
        stmt = stmt.where(Violation.event_id.in_(event_ids))
    rows = session.scalars(stmt).unique().all()
    for v in rows:
        _delete_violation_obj(session, v, root)
    session.flush()
    return len(rows)


def list_processing_runs(session: Session) -> list[dict]:
    """Return video processing run telemetry ordered most-recent first."""
    rows = session.scalars(select(ProcessingRun).order_by(ProcessingRun.id.desc())).all()
    return [
        {
            "run_id": r.id,
            "video_name": r.video_name,
            "camera_id": r.camera_id,
            "status": r.status,
            "processed_frames": r.processed_frames,
            "total_frames": r.total_frames,
            "processing_fps": r.processing_fps,
            "total_vehicles": r.total_vehicles,
            "total_motorcycles": r.total_motorcycles,
            "total_violations": r.total_violations,
            "plates_recognized": r.plates_recognized,
            "avg_ocr_latency_ms": r.avg_ocr_latency_ms,
            "output_video_path": r.output_video_path,
            "started_at": r.started_at.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for r in rows
    ]


def reset_all_records(session: Session, allowed_root: Path | None = None) -> dict[str, int]:
    root = (allowed_root or DATA_DIR).resolve()
    viols_deleted = delete_violations(session, event_ids=None, allowed_root=root)

    runs = session.scalars(select(ProcessingRun)).all()
    for r in runs:
        if r.output_video_path:
            p = Path(r.output_video_path)
            if p.is_file() and _is_within_root(p, root):
                p.unlink(missing_ok=True)
        session.delete(r)

    veh_res = session.execute(delete(Vehicle))
    cam_res = session.execute(delete(Camera))
    session.flush()
    return {
        "violations": viols_deleted,
        "runs": len(runs),
        "vehicles": int(veh_res.rowcount or 0),
        "cameras": int(cam_res.rowcount or 0),
    }


def purge_old_evidence(
    session: Session, retention_days: int = 30, allowed_root: Path | None = None
) -> int:
    if retention_days < 1:
        raise ValueError("retention_days must be >= 1 to prevent accidental full wipe.")

    root = (allowed_root or DATA_DIR).resolve()
    cutoff = utcnow_naive() - timedelta(days=retention_days)
    old_violations = session.scalars(
        select(Violation)
        .options(joinedload(Violation.evidence))
        .where(Violation.timestamp < cutoff)
    ).unique().all()

    for v in old_violations:
        _delete_violation_obj(session, v, root)
    session.flush()
    return len(old_violations)
