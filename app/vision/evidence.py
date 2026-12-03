"""Low-light enhancement, privacy blur, frame annotation, and H.264 evidence writers."""

import logging
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from app.config import CLIPS_DIR, EVIDENCE_DIR, PLATES_DIR
from app.vision.associator import box_iou

_LOGGER = logging.getLogger(__name__)


def is_low_light_frame(frame_bgr: np.ndarray, threshold: float = 85.0) -> bool:
    """Return True when mean grayscale luminance falls below threshold."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) < threshold


def apply_low_light_enhancement(frame_bgr: np.ndarray, gamma: float = 1.4) -> np.ndarray:
    """Boost dim CCTV footage via LAB L-channel CLAHE + gamma LUT."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    inv_gamma = 1.0 / max(0.1, gamma)
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
    )
    return cv2.LUT(merged, table)


def apply_privacy_blur(
    frame_bgr: np.ndarray,
    keep_boxes: Sequence[Sequence[float]],
    blur_boxes: Sequence[Sequence[float]],
) -> np.ndarray:
    """Blur bystander heads/plates that do not overlap active violating vehicles."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    for box in blur_boxes:
        if any(box_iou(box, kb) > 0.15 for kb in keep_boxes):
            continue
        x1 = max(0, min(w - 1, int(round(box[0]))))
        y1 = max(0, min(h - 1, int(round(box[1]))))
        x2 = max(0, min(w, int(round(box[2]))))
        y2 = max(0, min(h, int(round(box[3]))))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        roi = out[y1:y2, x1:x2]
        ksize = max(15, ((min(x2 - x1, y2 - y1) // 3) | 1))
        out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize, ksize), 0)
    return out


_EXTRA_KIND_COLORS = {
    "helmet": (40, 200, 90),
    "license_plate": (235, 190, 40),
    "motorcyclist": (210, 140, 60),
    "vehicle": (210, 140, 60),
    "violation": (30, 50, 235),
}


def draw_annotations(
    frame_bgr: np.ndarray,
    tracks: list[dict],
    stop_line_y: int | None = None,
    permitted_direction: str | None = None,
    extra_boxes: list[dict] | None = None,
) -> np.ndarray:
    """Overlay vehicle boxes, track IDs, helmet/plate/violation badges, and calibration guides."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if stop_line_y is not None and 0 <= stop_line_y < h:
        cv2.line(out, (0, stop_line_y), (w, stop_line_y), (0, 80, 255), 2)
        cv2.putText(
            out,
            "STOP LINE",
            (12, max(20, stop_line_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 80, 255),
            2,
        )
    if permitted_direction:
        cv2.putText(
            out,
            f"FLOW: {permitted_direction.upper()}",
            (w - 160, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 200, 60),
            2,
        )

    for eb in extra_boxes or []:
        x1, y1, x2, y2 = [int(round(v)) for v in eb["bbox"]]
        kind = str(eb.get("kind", "vehicle")).lower()
        color = _EXTRA_KIND_COLORS.get(kind, (210, 140, 60))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        lbl = f"{eb.get('label', kind)} {eb.get('conf', 0.0):.0%}"
        cv2.rectangle(
            out, (x1, max(0, y1 - 20)), (min(w, x1 + len(lbl) * 7 + 8), y1), color, -1
        )
        cv2.putText(
            out,
            lbl,
            (x1 + 3, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    for tr in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in tr["bbox"]]
        viol = tr.get("violation")
        color = (30, 50, 235) if viol else (40, 200, 90)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        vid = tr.get("vehicle_id", f"VEH_{tr.get('track_id', 0)}")
        conf = tr.get("conf", 0.0)
        label = f"{vid} | {tr.get('label', 'Vehicle')} {conf:.0%}"
        if viol:
            label += f" | {viol}"
        cv2.rectangle(
            out, (x1, max(0, y1 - 24)), (min(w, x1 + len(label) * 8 + 10), y1), color, -1
        )
        cv2.putText(
            out,
            label,
            (x1 + 4, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def transcode_to_h264(raw_mp4_path: Path, out_mp4_path: Path) -> bool:
    """Transcode OpenCV MP4 to browser-playable H.264 MP4 via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_mp4_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        _LOGGER.warning("ffmpeg transcode failed for %s: %s", raw_mp4_path.name, exc)
        return False
    if proc.returncode != 0:
        _LOGGER.warning("ffmpeg exited %s for %s: %s", proc.returncode, raw_mp4_path.name, proc.stderr[-300:])
        return False
    return out_mp4_path.is_file()


def _encode_evidence_clip(
    frames: list[np.ndarray],
    raw_clip: Path,
    final_clip: Path,
    fps: float,
) -> str | None:
    ch, cw = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(raw_clip),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, float(fps)),
        (cw, ch),
    )
    for frm in frames:
        if frm.shape[:2] != (ch, cw):
            frm = cv2.resize(frm, (cw, ch))
        writer.write(frm)
    writer.release()
    tmp_final = final_clip.with_name(f"{final_clip.stem}.h264.tmp.mp4")
    if transcode_to_h264(raw_clip, tmp_final):
        raw_clip.unlink(missing_ok=True)
        tmp_final.replace(final_clip)
        return str(final_clip)
    tmp_final.unlink(missing_ok=True)
    if raw_clip.is_file():
        raw_clip.replace(final_clip)
        return str(final_clip)
    return None


def encode_evidence_clip_for_event(
    event_id: str,
    frames: list[np.ndarray],
    fps: float,
) -> str | None:
    """Encode rolling frames into CLIPS_DIR/<event_id>.mp4 atomically."""
    if len(frames) < 2:
        return None
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    raw_clip = CLIPS_DIR / f"{event_id}_raw.mp4"
    final_clip = CLIPS_DIR / f"{event_id}.mp4"
    return _encode_evidence_clip(frames, raw_clip, final_clip, fps)


def save_evidence_artifacts(
    *,
    event_id: str,
    raw_frame: np.ndarray,
    annotated_frame: np.ndarray,
    plate_crop: np.ndarray | None,
    timestamp_str: str,
    camera_id: str,
    vehicle_id: str,
    violation_label: str,
    rolling_frames: Sequence[np.ndarray] = (),
    fps: float = 10.0,
    clip_executor: ThreadPoolExecutor | None = None,
    defer_clip_submit: bool = False,
) -> dict[str, str | None]:
    """Save annotated JPG (with evidence banner), raw JPG, plate crop, and H.264 video clip."""
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    PLATES_DIR.mkdir(parents=True, exist_ok=True)

    stamped = annotated_frame.copy()
    h, w = stamped.shape[:2]
    cv2.rectangle(stamped, (0, 0), (w, 34), (15, 23, 42), -1)
    banner = f"{event_id} | {vehicle_id} | {violation_label} | {camera_id} | {timestamp_str}"
    cv2.putText(
        stamped,
        banner,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )

    image_path = EVIDENCE_DIR / f"{event_id}.jpg"
    raw_image_path = EVIDENCE_DIR / f"{event_id}_raw.jpg"
    cv2.imwrite(str(image_path), stamped)
    cv2.imwrite(str(raw_image_path), raw_frame)

    plate_path_str: str | None = None
    if plate_crop is not None and plate_crop.size > 0:
        plate_path = PLATES_DIR / f"{event_id}_plate.jpg"
        cv2.imwrite(str(plate_path), plate_crop)
        plate_path_str = str(plate_path)

    clip_path_str: str | None = None
    if len(rolling_frames) >= 2:
        raw_clip = CLIPS_DIR / f"{event_id}_raw.mp4"
        final_clip = CLIPS_DIR / f"{event_id}.mp4"
        if defer_clip_submit:
            clip_path_str = str(final_clip)
        else:
            frames_copy = list(rolling_frames)
            if clip_executor is not None:
                clip_executor.submit(_encode_evidence_clip, frames_copy, raw_clip, final_clip, fps)
                clip_path_str = str(final_clip)
            else:
                clip_path_str = _encode_evidence_clip(frames_copy, raw_clip, final_clip, fps)

    return {
        "image_path": str(image_path),
        "raw_image_path": str(raw_image_path),
        "number_plate_crop": plate_path_str,
        "video_path": clip_path_str,
    }
