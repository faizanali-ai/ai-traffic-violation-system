"""SQLAlchemy ORM models for traffic violation detection and audit persistence."""

from datetime import UTC, datetime

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow_naive() -> datetime:
    """Return current UTC time without tzinfo for consistent SQLite comparisons."""
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    """Base declarative class."""


class Camera(Base):
    __tablename__ = "cameras"

    camera_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    camera_name: Mapped[str] = mapped_column(String(128))
    location: Mapped[str] = mapped_column(String(256), default="")
    video_source: Mapped[str] = mapped_column(String(512), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive)

    violations: Mapped[list["Violation"]] = relationship(back_populates="camera")


class Vehicle(Base):
    __tablename__ = "vehicles"
    __table_args__ = (UniqueConstraint("source_video_id", "vehicle_id", name="uq_video_vehicle"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vehicle_id: Mapped[str] = mapped_column(String(64), index=True)
    vehicle_type: Mapped[str] = mapped_column(String(64))
    registration_number: Mapped[str] = mapped_column(String(32), default="Not Recognized")
    first_detected_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive)
    last_detected_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive)
    source_video_id: Mapped[str] = mapped_column(String(128), index=True)


class ProcessingRun(Base):
    __tablename__ = "processing_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_name: Mapped[str] = mapped_column(String(256))
    camera_id: Mapped[str] = mapped_column(String(64), default="CAM_01")
    status: Mapped[str] = mapped_column(String(32), default="running")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    total_frames: Mapped[int] = mapped_column(Integer, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, default=0)
    processing_fps: Mapped[float] = mapped_column(Float, default=0.0)
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    total_vehicles: Mapped[int] = mapped_column(Integer, default=0)
    total_motorcycles: Mapped[int] = mapped_column(Integer, default=0)
    total_violations: Mapped[int] = mapped_column(Integer, default=0)
    plates_recognized: Mapped[int] = mapped_column(Integer, default=0)
    avg_ocr_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    output_video_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Violation(Base):
    __tablename__ = "violations"

    event_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    vehicle_id: Mapped[str] = mapped_column(String(64), index=True)
    vehicle_type: Mapped[str] = mapped_column(String(64), default="Motorcycle")
    violation_type: Mapped[str] = mapped_column(String(64), index=True)
    registration_number: Mapped[str] = mapped_column(String(32), default="Not Recognized", index=True)
    ocr_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    rider_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive, index=True)
    confidence_score: Mapped[float] = mapped_column(Float)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.camera_id"), index=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("processing_runs.id"), nullable=True)
    source_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="Pending Review", index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive)

    camera: Mapped["Camera"] = relationship(back_populates="violations")
    evidence: Mapped["Evidence | None"] = relationship(
        back_populates="violation", cascade="all, delete-orphan", uselist=False
    )
    verifications: Mapped[list["Verification"]] = relationship(
        back_populates="violation",
        cascade="all, delete-orphan",
        order_by="Verification.verification_id",
    )


class Evidence(Base):
    __tablename__ = "evidence"

    evidence_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(
        ForeignKey("violations.event_id", ondelete="CASCADE"), unique=True
    )
    image_path: Mapped[str] = mapped_column(String(512))
    raw_image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    video_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    number_plate_crop: Mapped[str | None] = mapped_column(String(512), nullable=True)
    image_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    raw_image_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    video_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive)

    violation: Mapped["Violation"] = relationship(back_populates="evidence")


class Verification(Base):
    __tablename__ = "verifications"

    verification_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(
        ForeignKey("violations.event_id", ondelete="CASCADE"), index=True
    )
    reviewer_status: Mapped[str] = mapped_column(String(32))
    reviewer_name: Mapped[str] = mapped_column(String(128), default="Operator")
    corrected_plate: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reviewer_notes: Mapped[str] = mapped_column(Text, default="")
    reviewed_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow_naive)

    violation: Mapped["Violation"] = relationship(back_populates="verifications")
