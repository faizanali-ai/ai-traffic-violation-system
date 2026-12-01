"""Violation fusion, sliding-window temporal voting, best-frame selection, and trajectory checks."""

from collections import defaultdict, deque
from collections.abc import Sequence

import cv2
import numpy as np

from app.vision.associator import box_center, box_iou


def fuse_helmet_evidence(
    train2_helmets: list[tuple[Sequence[float], float]],
    verify_preds: list[tuple[str, float, Sequence[float]]],
    head_box: Sequence[float] | None = None,
) -> str:
    """Conservative conflict resolution: never treat missing helmet box alone as violation."""
    for h_box, h_conf in train2_helmets:
        if h_conf >= 0.32 and (head_box is None or box_iou(h_box, head_box) >= 0.05):
            return "helmet"

    for label, conf, v_box in verify_preds:
        if (
            label == "helmet"
            and conf >= 0.45
            and (head_box is None or box_iou(v_box, head_box) >= 0.05)
        ):
            return "helmet"

    for label, conf, v_box in verify_preds:
        vw = float(v_box[2] - v_box[0])
        vh = float(v_box[3] - v_box[1])
        if (
            label == "no_helmet"
            and conf >= 0.42
            and min(vw, vh) >= 18.0
            and (head_box is None or box_iou(v_box, head_box) >= 0.05)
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
    """Tracks the sharpest, largest crop per track ID for high-accuracy ANPR and evidence."""

    def __init__(self) -> None:
        self._best: dict[int, dict] = {}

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
        prev = self._best.get(track_id)
        if prev is None or score > prev["score"]:
            self._best[track_id] = {
                "score": score,
                "crop_bgr": crop_bgr.copy(),
                "bbox": list(bbox),
                "raw_frame": raw_frame.copy(),
                "frame_idx": frame_idx,
                "blur_boxes": [list(b) for b in blur_boxes],
                "keep_boxes": [list(b) for b in keep_boxes],
                "plate_boxes": [list(b) for b in plate_boxes] if plate_boxes else None,
            }
            return True
        return False

    def attach_plate_boxes(
        self, track_id: int, frame_idx: int, plate_boxes: list[list[float]]
    ) -> None:
        """Store frame-coord plate detections when frame_idx matches the track's best frame."""
        entry = self._best.get(track_id)
        if entry is not None and entry["frame_idx"] == frame_idx and plate_boxes:
            entry["plate_boxes"] = [list(b) for b in plate_boxes]

    def update_keep_boxes(
        self, track_id: int, frame_idx: int, keep_boxes: Sequence[Sequence[float]]
    ) -> None:
        """Store rider-aware keep boxes when frame_idx matches the track's best frame."""
        entry = self._best.get(track_id)
        if entry is not None and entry["frame_idx"] == frame_idx and keep_boxes:
            entry["keep_boxes"] = [list(b) for b in keep_boxes]

    def prune_stale(self, current_frame_idx: int, max_age_frames: int = 150) -> None:
        """Drop buffered frames for tracks not updated within max_age_frames."""
        stale = [
            tid
            for tid, entry in self._best.items()
            if (current_frame_idx - entry["frame_idx"]) > max_age_frames
        ]
        for tid in stale:
            del self._best[tid]

    def get_best(self, track_id: int) -> dict | None:
        return self._best.get(track_id)


class TrajectoryAnalyzer:
    """Detects stop-line crossings and wrong-side driving from multi-frame vehicle centroids."""

    _DIR_VECTORS = {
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
    ) -> None:
        self.stop_line_y = stop_line_y
        self.permitted_direction = (
            permitted_direction.lower() if permitted_direction else None
        )
        self.red_light_active = red_light_active
        self._history: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=15)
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
        hist.append((cx, cy))
        events: list[str] = []

        if len(hist) < 4:
            return events

        is_red = self.red_light_active if red_light_active is None else red_light_active
        if self.stop_line_y is not None and is_red:
            prev_y = hist[-2][1]
            curr_y = hist[-1][1]
            crossed = (prev_y < self.stop_line_y <= curr_y) or (
                prev_y > self.stop_line_y >= curr_y
            )
            if crossed and (track_id, "Stop-Line Violation") not in self._emitted:
                self._emitted.add((track_id, "Stop-Line Violation"))
                events.append("Stop-Line Violation")

        if self.permitted_direction in self._DIR_VECTORS and len(hist) >= 5:
            dx = hist[-1][0] - hist[0][0]
            dy = hist[-1][1] - hist[0][1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist >= 25.0:
                px, py = self._DIR_VECTORS[self.permitted_direction]
                cos_sim = (dx * px + dy * py) / dist
                if cos_sim <= -0.55 and (track_id, "Wrong-Side Driving") not in self._emitted:
                    self._emitted.add((track_id, "Wrong-Side Driving"))
                    events.append("Wrong-Side Driving")

        return events
