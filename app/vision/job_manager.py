"""Background video processing job manager with live preview, feed, and cancellation."""

import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import Engine

from app.config import CAMERA_ID, CAMERA_LOCATION, CONFIDENCE_THRESHOLD, TARGET_ANALYSIS_FPS
from app.db.database import get_default_engine, get_session, upsert_camera
from app.db.models import ProcessingRun
from app.vision.pipeline_common import get_proc_hook
from app.vision.video_pipeline import process_video


class JobManager:
    """Manages one background video processing job with live preview, feed, and cancellation."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_default_engine()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._starting = False
        self._cancel_event = threading.Event()
        self._active_run_id: int | None = None
        self._latest_preview_jpeg: bytes | None = None
        self._recent_events: deque[dict] = deque(maxlen=25)
        self._last_error: str | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._starting or (self._thread is not None and self._thread.is_alive())

    def get_active_run_id(self) -> int | None:
        with self._lock:
            return self._active_run_id

    def get_latest_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_preview_jpeg

    def get_recent_events(self) -> list[dict]:
        with self._lock:
            return list(self._recent_events)

    def get_last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def cancel(self) -> None:
        self._cancel_event.set()

    def get_status(self, run_id: int | None = None) -> dict | None:
        target_id = run_id or self.get_active_run_id()
        if target_id is None:
            return None
        with get_session(self.engine) as s:
            r = s.get(ProcessingRun, target_id)
            if r is None:
                return None
            return {
                "run_id": r.id,
                "video_name": r.video_name,
                "status": r.status,
                "progress": r.progress,
                "processed_frames": r.processed_frames,
                "total_frames": r.total_frames,
                "processing_fps": r.processing_fps,
                "total_vehicles": r.total_vehicles,
                "total_motorcycles": r.total_motorcycles,
                "total_violations": r.total_violations,
                "output_video_path": r.output_video_path,
                "error_message": r.error_message,
            }

    def start_video_job(
        self,
        *,
        video_path: str | Path,
        camera_id: str = CAMERA_ID,
        camera_location: str = CAMERA_LOCATION,
        target_analysis_fps: float = TARGET_ANALYSIS_FPS,
        every_frame: bool = False,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        low_light: bool = False,
        privacy_blur: bool = True,
        stop_line_y: int | None = None,
        permitted_direction: str | None = None,
        red_light_active: bool = True,
    ) -> int:
        with self._lock:
            if self._starting or (self._thread is not None and self._thread.is_alive()):
                raise RuntimeError("A processing job is already running. Cancel it first.")
            self._starting = True

        try:
            src = Path(video_path)
            cap = cv2.VideoCapture(str(src))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
            cap.release()

            with get_session(self.engine) as s:
                upsert_camera(s, camera_id, camera_id, camera_location, src.name)
                run_row = ProcessingRun(
                    video_name=src.name,
                    camera_id=camera_id,
                    status="running",
                    total_frames=total_frames,
                )
                s.add(run_row)
                s.flush()
                run_id = run_row.id

            def _on_preview(frame_bgr: np.ndarray) -> None:
                ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self._lock:
                        self._latest_preview_jpeg = buf.tobytes()

            def _on_event(ev: dict) -> None:
                with self._lock:
                    self._recent_events.appendleft(ev)

            def _worker() -> None:
                try:
                    proc_fn = get_proc_hook("process_video", process_video)
                    proc_fn(
                        video_path=src,
                        camera_id=camera_id,
                        camera_location=camera_location,
                        target_analysis_fps=target_analysis_fps,
                        every_frame=every_frame,
                        conf_threshold=conf_threshold,
                        low_light=low_light,
                        privacy_blur=privacy_blur,
                        stop_line_y=stop_line_y,
                        permitted_direction=permitted_direction,
                        red_light_active=red_light_active,
                        engine=self.engine,
                        cancel_event=self._cancel_event,
                        preview_callback=_on_preview,
                        event_callback=_on_event,
                        run_id=run_id,
                    )
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)

            with self._lock:
                self._cancel_event.clear()
                self._active_run_id = run_id
                self._latest_preview_jpeg = None
                self._recent_events.clear()
                self._last_error = None
                self._thread = threading.Thread(
                    target=_worker, daemon=True, name=f"video-job-{run_id}"
                )
                self._thread.start()
            return run_id
        finally:
            with self._lock:
                self._starting = False
