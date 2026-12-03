"""Civic Forensic Dispatch — Streamlit Control Room entrypoint, header, and router."""

import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Ensure project root is importable when launched via `streamlit run app/dashboard/main.py`
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from app.config import RETENTION_DAYS, VIDEOS_DIR
from app.dashboard.theme import (
    inject_civic_theme,
)
from app.dashboard.theme import (
    status_badge_html as _status_badge_html,
)
from app.dashboard.views_forensics import (
    render_evaluation_tab,
    render_evidence_tab,
    render_records_tab,
    render_verification_tab,
    run_auto_retention_purge_once,
)
from app.dashboard.views_monitor import (
    render_overview_tab,
    render_photo_tab,
    render_video_tab,
)
from app.db.database import (
    create_evidence_zip,
    get_dashboard_stats,
    get_default_engine,
    get_session,
    init_db,
    mark_interrupted_runs,
)
from app.vision.processor import JobManager

st.set_page_config(
    page_title="Civic Forensic Dispatch — Traffic Control Room",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_civic_theme()


@st.cache_resource
def get_runtime():
    engine = get_default_engine()
    init_db(engine)
    with get_session(engine) as s:
        mark_interrupted_runs(s)
    return engine


ENGINE = get_runtime()


@st.cache_resource
def get_job_manager() -> JobManager:
    return JobManager(engine=ENGINE)


JOB_MANAGER = get_job_manager()


def _safe_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return cleaned or "upload.bin"


def _save_uploaded_bytes(filename: str, payload: bytes, base_dir: Path | None = None) -> Path:
    target_dir = (base_dir or (VIDEOS_DIR / "uploads")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()[:8]
    safe = _safe_filename(filename)
    stem = Path(safe).stem
    suffix = Path(safe).suffix
    dest = (target_dir / f"{stem}_{digest}{suffix}").resolve()
    dest.relative_to(target_dir)
    if not dest.exists():
        dest.write_bytes(payload)
    return dest


def _save_uploaded_file(uploaded_file, subdir: str) -> Path:
    cache_key = f"upload_{subdir}_{uploaded_file.name}_{uploaded_file.size}"
    cached = st.session_state.get(cache_key)
    if cached and Path(cached).is_file():
        return Path(cached)
    payload = bytes(uploaded_file.getbuffer())
    dest = _save_uploaded_bytes(uploaded_file.name, payload, VIDEOS_DIR / subdir)
    st.session_state[cache_key] = str(dest)
    return dest


def _safe_delete_file(file_path: str | Path, allowed_root: Path) -> bool:
    """Delete a file only when it resolves strictly inside allowed_root."""
    try:
        target = Path(file_path).resolve()
        target.relative_to(allowed_root.resolve())
    except ValueError:
        return False
    if target.is_file():
        target.unlink(missing_ok=True)
        return True
    return False


def _clear_staged_uploads(
    uploads_dir: Path | None = None,
    session_state: Any | None = None,
    *,
    subdir: str = "uploads",
    nonce_key: str = "photo_uploader_nonce",
    result_keys: tuple[str, ...] = ("photo_results",),
    reset_all_uploaders: bool = False,
) -> int:
    """Delete staged files in uploads_dir and reset uploader/result session state."""
    state = st.session_state if session_state is None else session_state
    target_dirs = (
        [VIDEOS_DIR / "uploads", VIDEOS_DIR / "video_uploads"]
        if reset_all_uploaders
        else [uploads_dir or (VIDEOS_DIR / subdir)]
    )
    removed = 0
    for d in target_dirs:
        root = d.resolve()
        if root.is_dir():
            for file_path in list(root.rglob("*")):
                if _safe_delete_file(file_path, root):
                    removed += 1

    key_prefixes = ("upload_",) if reset_all_uploaders else (f"upload_{subdir}_",)
    for key in [k for k in list(state.keys()) if str(k).startswith(key_prefixes)]:
        state.pop(key, None)

    keys_to_clear = (
        (
            "photo_results",
            "active_video_run_id",
            "last_video_path",
            "verify_event_id",
            "verify_last_idx",
            "ver_jump_select",
            "ev_incident_select",
            "ver_flash_msg",
        )
        if reset_all_uploaders
        else result_keys
    )
    for rkey in keys_to_clear:
        state.pop(rkey, None)

    nonces = (
        ("photo_uploader_nonce", "video_uploader_nonce")
        if reset_all_uploaders
        else (nonce_key,)
    )
    for nkey in nonces:
        state[nkey] = int(state.get(nkey, 0)) + 1
    return removed


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_evidence_zip(
    event_id: str,
    verification_status: str,
    registration_number: str,
    timestamp: str,
    image_path: str,
    video_sha256: str = "",
) -> bytes:
    _ = (verification_status, registration_number, timestamp, image_path, video_sha256)
    with get_session(ENGINE) as s:
        return create_evidence_zip(s, event_id).getvalue()


def _build_markdown_report(metrics: dict, stats: dict, bench: dict | None) -> str:
    prec_str = (
        f"{metrics['verified_precision']:.1%}"
        if metrics["verified_precision"] is not None
        else "N/A (no reviewed cases yet)"
    )
    lines = [
        "# Traffic Violation System — Evaluation Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## System & Operational Metrics",
        f"- Total Vehicles Detected: {stats['total_vehicles']} ({stats['total_motorcycles']} motorcycles)",
        f"- Total Violations Flagged: {stats['total_violations']} (No Helmet: {stats['no_helmet_count']}, Triple Riding: {stats['triple_riding_count']}, Other: {stats['other_violations_count']})",
        f"- Human-Verified Precision: {prec_str} ({metrics['approved']} approved / {metrics['rejected']} rejected)",
        f"- Plate Recognition Rate: {metrics['plate_recognition_rate']:.1%} (Unreadable: {metrics['unreadable_rate']:.1%})",
        f"- Average Processing Speed: {metrics['avg_processing_fps']:.2f} FPS across {metrics['completed_runs']} completed run(s)",
        f"- Average OCR Latency: {metrics['avg_ocr_latency_ms']:.1f} ms",
        "",
    ]
    if bench:
        lines.extend(
            [
                "## Ground-Truth Dataset Benchmark (`VTPAI03/test/`)",
                f"- Images Evaluated: {bench['images_evaluated']}",
                f"- Overall Precision: {bench['precision']:.4f}",
                f"- Overall Recall: {bench['recall']:.4f}",
                f"- Overall F1-Score: {bench['f1']:.4f}",
                "",
                "| Class | Precision | Recall | F1 | TP | FP | FN |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cname, cstats in bench["per_class"].items():
            lines.append(
                f"| {cname} | {cstats['precision']:.4f} | {cstats['recall']:.4f} | "
                f"{cstats['f1']:.4f} | {cstats['tp']} | {cstats['fp']} | {cstats['fn']} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Documented Model Limitations",
            "- Distant or motion-blurred number plates below minimum OCR confidence (`< 0.35`) are explicitly labeled `Not Recognized` rather than fabricated.",
            "- Severe occlusion or heavy nighttime glare can degrade helmet/rider association; Low-Light Enhancement (LAB CLAHE + Gamma) mitigates dim CCTV footage.",
            "- Stop-line and wrong-side checks require Frame-1 visual calibration matching the camera perspective.",
        ]
    )
    return "\n".join(lines)


def _navigate_to(target: str) -> None:
    st.session_state["active_nav"] = target


def _render_header(pending_count: int, is_live_job: bool) -> None:
    state_pill = _status_badge_html("LIVE JOB" if is_live_job else "SYSTEM READY")
    pending_pill = (
        _status_badge_html(f"Pending Review: {pending_count}")
        if pending_count > 0
        else _status_badge_html("Queue Clear")
    )
    st.markdown(
        f"""
        <div class="civic-header">
          <div>
            <p class="civic-kicker">MUNICIPAL TRAFFIC ENFORCEMENT · FORENSIC DISPATCH</p>
            <p class="civic-title">Traffic Violation Control Room</p>
            <p class="civic-subtitle">Multi-Model Helmet &amp; Triple-Riding Detection, ByteTrack Trajectory, ANPR &amp; Human Oversight</p>
          </div>
          <div class="civic-header-pills">{state_pill}{pending_pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


_NAV_ITEMS = [
    "Overview",
    "Photo Scan",
    "Live Video",
    "Records",
    "Evidence",
    "Verify",
    "Eval & Ops",
]


def main() -> None:
    run_auto_retention_purge_once(
        ENGINE, st.session_state, RETENTION_DAYS, _cached_evidence_zip.clear
    )
    with get_session(ENGINE) as s:
        pending_count = int(get_dashboard_stats(s)["pending_verification"])
    is_live_job = JOB_MANAGER.is_running()

    _render_header(pending_count, is_live_job)

    if "active_nav" not in st.session_state or st.session_state["active_nav"] not in _NAV_ITEMS:
        st.session_state["active_nav"] = "Overview"
    active_view = st.session_state["active_nav"]

    nav_cols = st.columns([1.0, 1.1, 1.05, 0.95, 1.0, 1.15, 1.05])
    for col, item in zip(nav_cols, _NAV_ITEMS):
        label = (
            f"Verify ({pending_count})"
            if item == "Verify" and pending_count > 0
            else item
        )
        col.button(
            label,
            type="primary" if active_view == item else "secondary",
            use_container_width=True,
            key=f"nav_btn_{item}",
            on_click=_navigate_to,
            args=(item,),
        )

    if active_view == "Overview":
        render_overview_tab(ENGINE, _navigate_to)
    elif active_view == "Photo Scan":
        render_photo_tab(
            ENGINE,
            _save_uploaded_file,
            _clear_staged_uploads,
            _safe_delete_file,
            videos_dir=VIDEOS_DIR,
        )
    elif active_view == "Live Video":
        render_video_tab(
            ENGINE,
            JOB_MANAGER,
            _save_uploaded_file,
            _clear_staged_uploads,
            videos_dir=VIDEOS_DIR,
        )
    elif active_view == "Records":
        render_records_tab(ENGINE, _cached_evidence_zip.clear)
    elif active_view == "Evidence":
        render_evidence_tab(ENGINE, _cached_evidence_zip, _cached_evidence_zip.clear)
    elif active_view == "Verify":
        render_verification_tab(ENGINE, _cached_evidence_zip.clear)
    elif active_view == "Eval & Ops":
        render_evaluation_tab(
            ENGINE,
            _build_markdown_report,
            _clear_staged_uploads,
            _safe_delete_file,
            _cached_evidence_zip.clear,
            is_job_running=is_live_job,
            videos_dir=VIDEOS_DIR,
        )


if __name__ == "__main__":
    main()
