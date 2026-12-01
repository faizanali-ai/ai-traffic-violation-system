"""Violation fusion, sliding-window temporal voting, best-frame selection, and trajectory checks."""

from collections import defaultdict, deque
from collections.abc import Sequence
from typing import ClassVar

import cv2
import numpy as np

from app.vision.associator import box_center


def box_ioa(inner_box: Sequence[float], container_box: Sequence[float]) -> float:
    """Intersection area divided by inner_box area (robust when inner_box << container_box)."""
    ix1 = max(float(inner_box[0]), float(container_box[0]))
    iy1 = max(float(inner_box[1]), float(container_box[1]))
    ix2 = min(float(inner_box[2]), float(container_box[2]))
    iy2 = min(float(inner_box[3]), float(container_box[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    inner_area = max(
        1.0,
        (float(inner_box[2]) - float(inner_box[0]))
        * (float(inner_box[3]) - float(inner_box[1])),
    )
    return inter / inner_area


def fuse_helmet_evidence(
    train2_helmets: list[tuple[Sequence[float], float]],
    verify_preds: list[tuple[str, float, Sequence[float]]],
    head_box: Sequence[float] | None = None,
) -> str:
    """Conservative conflict resolution: never treat missing helmet box alone as violation."""
    for h_box, h_conf in train2_helmets:
        if h_conf >= 0.32 and (head_box is None or box_ioa(h_box, head_box) >= 0.35):
            return "helmet"

    for label, conf, v_box in verify_preds:
        if (
            label == "helmet"
            and conf >= 0.45
            and (head_box is None or box_ioa(v_box, head_box) >= 0.35)
        ):
            return "helmet"

    for label, conf, v_box in verify_preds:
        vw = float(v_box[2] - v_box[0])
        vh = float(v_box[3] - v_box[1])
        if (
            label == "no_helmet"
            and conf >= 0.42
            and min(vw, vh) >= 18.0
            and (head_box is None or box_ioa(v_box, head_box) >= 0.35)
        ):
            return "no_helmet"

    return "uncertain"


class SlidingWindowVoter:
    """Requires >= min_votes positive frames in the last window_size checks, deduplicated per incident."""

    def __init__(self, window_size: int = 5, min_votes: int = 3):
        self.window_size = window_size
        self.min_votes = min_votes
        self._windows: dict[tuple[int, str], deque[bool]] = defaultdict(
            lambda: deque(maxlen=self.window_size)
        )
        self._confirmed: set[tuple[int, str]] = set()

    def update(self, track_id: int, violation_type: str, is_positive: bool) -> bool:
        key = (track_id, violation_type)
        if key in self._confirmed:
            return False
        win = self._windows[key]
        win.append(bool(is_positive))
        if sum(win) >= self.min_votes:
            self._confirmed.add(key)
            return True
        return False

    def is_confirmed(self, track_id: int, violation_type: str) -> bool:
        return (track_id, violation_type) in self._confirmed


class BestFrameSelector:
    """Tracks the sharpest full crop AND sharpest plate-bearing crop per track ID."""

    def __init__(self) -> None:
        self._best: dict[int, dict] = {}
        self._best_plate: dict[int, dict] = {}
        self._latest: dict[int, dict] = {}

    @staticmethod
    def score_crop(crop_bgr: np.ndarray) -> float:
        if crop_bgr is None or crop_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        area = float(crop_bgr.shape[0] * crop_bgr.shape[1])
        return sharpness * (area ** 0.5)

    def consider(
        self,
        track_id: int,
        crop_bgr: np.ndarray,
        bbox: Sequence[float],
        *,
        raw_frame: np.ndarray,
        frame_idx: int,
        blur_boxes: Sequence[Sequence[float]] = (),
        keep_boxes: Sequence[Sequence[float]] = (),
        plate_boxes: list[list[float]] | None = None,
    ) -> bool:
        score = self.score_crop(crop_bgr)
        candidate = {
            "score": score,
            "crop_bgr": crop_bgr.copy(),
            "bbox": list(bbox),
            "raw_frame": raw_frame.copy(),
            "frame_idx": frame_idx,
            "blur_boxes": [list(b) for b in blur_boxes],
            "keep_boxes": [list(b) for b in keep_boxes],
            "plate_boxes": [list(b) for b in plate_boxes] if plate_boxes else None,
        }
        self._latest[track_id] = candidate

        if plate_boxes:
            prev_plate = self._best_plate.get(track_id)
            if prev_plate is None or score > prev_plate["score"]:
                self._best_plate[track_id] = dict(candidate)

        prev = self._best.get(track_id)
        if prev is None or score > prev["score"]:
            self._best[track_id] = candidate
            return True
        return False

    def attach_plate_boxes(
        self, track_id: int, frame_idx: int, plate_boxes: list[list[float]]
    ) -> None:
        """Preserve plate detections on matching best entry AND dedicated best_plate_entry."""
        if not plate_boxes:
            return
        copied_boxes = [list(b) for b in plate_boxes]
        entry = self._best.get(track_id)
        if entry is not None and entry["frame_idx"] == frame_idx:
            entry["plate_boxes"] = copied_boxes

        latest = self._latest.get(track_id)
        if latest is not None and latest["frame_idx"] == frame_idx:
            latest["plate_boxes"] = copied_boxes
            prev_plate = self._best_plate.get(track_id)
            if prev_plate is None or latest["score"] > prev_plate["score"]:
                self._best_plate[track_id] = dict(latest)

    def update_keep_boxes(
        self, track_id: int, frame_idx: int, keep_boxes: Sequence[Sequence[float]]
    ) -> None:
        """Store rider-aware keep boxes when frame_idx matches buffered entries."""
        if not keep_boxes:
            return
        copied = [list(b) for b in keep_boxes]
        for store in (self._best, self._best_plate, self._latest):
            entry = store.get(track_id)
            if entry is not None and entry["frame_idx"] == frame_idx:
                entry["keep_boxes"] = copied

    def prune_stale(self, current_frame_idx: int, max_age_frames: int = 150) -> None:
        """Drop buffered frames for tracks not updated within max_age_frames."""
        for store in (self._best, self._best_plate, self._latest):
            stale = [
                tid
                for tid, entry in store.items()
                if (current_frame_idx - entry["frame_idx"]) > max_age_frames
            ]
            for tid in stale:
                del store[tid]

    def get_best(self, track_id: int) -> dict | None:
        return self._best.get(track_id)

    def get_best_plate(self, track_id: int) -> dict | None:
        return self._best_plate.get(track_id)


class TrajectoryAnalyzer:
    """Detects stop-line crossings and wrong-side driving from multi-frame vehicle centroids."""

    _DIR_VECTORS: ClassVar[dict[str, tuple[float, float]]] = {
        "down": (0.0, 1.0),
        "up": (0.0, -1.0),
        "right": (1.0, 0.0),
        "left": (-1.0, 0.0),
    }

    def __init__(
        self,
        stop_line_y: int | None = None,
        permitted_direction: str | None = None,
        red_light_active: bool = True,
        analysis_fps: float = 10.0,
        stride: int = 1,
        jitter_px: float = 4.0,
    ) -> None:
        self.stop_line_y = stop_line_y
        self.permitted_direction = (
            permitted_direction.lower() if permitted_direction else None
        )
        self.red_light_active = red_light_active
        self.analysis_fps = max(0.5, float(analysis_fps))
        self.stride = max(1, int(stride))
        self.jitter_px = max(1.0, float(jitter_px))
        self._min_samples = max(3, min(4, round(self.analysis_fps * 0.4)))
        self._wrong_side_samples = max(3, min(5, round(self.analysis_fps * 0.5)))
        max_len = max(8, min(30, round(self.analysis_fps * 1.5)))
        self._history: dict[int, deque[tuple[float, float, int]]] = defaultdict(
            lambda: deque(maxlen=max_len)
        )
        self._emitted: set[tuple[int, str]] = set()

    def update(
        self,
        track_id: int,
        bbox: Sequence[float],
        frame_idx: int,
        red_light_active: bool | None = None,
    ) -> list[str]:
        cx, cy = box_center(bbox)
        hist = self._history[track_id]
        if hist and (frame_idx - hist[-1][2]) > max(30, self.stride * 30):
            hist.clear()
        hist.append((cx, cy, frame_idx))
        events: list[str] = []

        if len(hist) < self._min_samples:
            return events

        is_red = self.red_light_active if red_light_active is None else red_light_active
        if self.stop_line_y is not None and is_red:
            prev_y = hist[-2][1]
            curr_y = hist[-1][1]
            anchor_y = hist[0][1]
            line_y = float(self.stop_line_y)
            crossed_down = prev_y < line_y and curr_y >= line_y + self.jitter_px and (
                curr_y - anchor_y
            ) >= (self.jitter_px * 2.0)
            crossed_up = prev_y > line_y and curr_y <= line_y - self.jitter_px and (
                anchor_y - curr_y
            ) >= (self.jitter_px * 2.0)
            if (crossed_down or crossed_up) and (track_id, "Stop-Line Violation") not in self._emitted:
                self._emitted.add((track_id, "Stop-Line Violation"))
                events.append("Stop-Line Violation")

        if self.permitted_direction in self._DIR_VECTORS and len(hist) >= self._wrong_side_samples:
            dx = hist[-1][0] - hist[0][0]
            dy = hist[-1][1] - hist[0][1]
            dist = (dx * dx + dy * dy) ** 0.5
            min_disp = max(18.0, self.jitter_px * 5.0)
            if dist >= min_disp:
                px, py = self._DIR_VECTORS[self.permitted_direction]
                cos_sim = (dx * px + dy * py) / dist
                if cos_sim <= -0.55 and (track_id, "Wrong-Side Driving") not in self._emitted:
                    self._emitted.add((track_id, "Wrong-Side Driving"))
                    events.append("Wrong-Side Driving")

        return events
