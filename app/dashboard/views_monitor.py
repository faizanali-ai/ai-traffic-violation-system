"""Monitoring & detection views: Overview, Photo Scan, and Live Video Monitoring."""

import html
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.config import (
    BENCHMARK_TEST_DIR,
    CAMERA_ID,
    CONFIDENCE_THRESHOLD,
    DATASET_DIR,
    TARGET_ANALYSIS_FPS,
    VIDEOS_DIR,
)
from app.dashboard.theme import (
    kpi_card,
    plate_chip_html,
    section_header,
    status_badge_html,
    style_plotly_fig,
)
from app.db.database import (
    get_dashboard_stats,
    get_session,
    list_processing_runs,
    list_violations,
)
from app.vision.evidence import draw_annotations, is_low_light_frame
from app.vision.processor import (
    extract_video_calibration_frame,
    generate_synthetic_test_video,
    process_single_image,
)

_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


def select_optimal_video_fps(native_fps: float, total_frames: int) -> tuple[float, bool]:
    """Choose optimal (target_fps, every_frame) automatically for a video stream."""
    safe_native = float(native_fps) if native_fps and native_fps > 0 else float(TARGET_ANALYSIS_FPS)
    if 0 < int(total_frames) <= 150:
        return (round(max(1.0, safe_native), 2), True)
    return (round(max(1.0, min(safe_native, float(TARGET_ANALYSIS_FPS))), 2), False)


def should_auto_run_signature(state: dict, key: str, sig: Any) -> bool:
    """Return True once per unique input/config signature so Streamlit reruns do not re-trigger."""
    if state.get(key) == sig:
        return False
    state[key] = sig
    return True


def _resolve_photo_low_light(img_path: Path, mode: str) -> bool:
    if mode == "Force On":
        return True
    if mode == "Force Off":
        return False
    img = cv2.imread(str(img_path))
    return is_low_light_frame(img) if img is not None else False


def _deferred_file_bytes(file_path: str | Path) -> Callable[[], bytes]:
    """Return a zero-arg callable that reads file bytes only when download is clicked."""
    target = Path(file_path)

    def _read() -> bytes:
        return target.read_bytes()

    return _read


@st.cache_data(show_spinner=False)
def get_cached_calibration_frame(
    video_path_str: str, mtime_ns: int, low_light: bool
) -> tuple[Any, dict]:
    """Cache Frame-1 calibration extraction keyed by path, mtime, and low-light toggle."""
    _ = mtime_ns
    return extract_video_calibration_frame(video_path_str, low_light=low_light)


def sync_split_photo_selection(
    session_state: dict[str, Any],
    sample_photos: list[Path],
    key: str = "photo_sample_select",
) -> None:
    """Drop stale paths from another split without forcing a default photo on empty selection."""
    if key not in session_state:
        return
    valid_set = set(sample_photos)
    valid_sel = [p for p in session_state[key] if p in valid_set]
    if len(valid_sel) != len(session_state[key]):
        session_state[key] = valid_sel


def discover_sample_videos(videos_dir: Path | None = None) -> list[Path]:
    """List staged reference videos, excluding generated annotated runs and temp files."""
    root = videos_dir or VIDEOS_DIR
    if not root.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in _VIDEO_SUFFIXES:
            continue
        if p.name.startswith("annotated_run_") or ".tmp." in p.name:
            continue
        found.append(p)
    return found


def render_overview_tab(engine: Any, navigate_fn: Callable[[str], None]) -> None:
    """Render the operational telemetry ledger, charts, and recent incidents strip."""
    with get_session(engine) as s:
        stats = get_dashboard_stats(s)
        rows = list_violations(s)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.markdown(
        kpi_card("Vehicles", str(stats["total_vehicles"]), f"{stats['unique_vehicles']} unique IDs"),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card("Motorcycles", str(stats["total_motorcycles"])),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card(
            "Total Violations",
            str(stats["total_violations"]),
            tone="vermilion" if stats["total_violations"] > 0 else "neutral",
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card(
            "No Helmet",
            str(stats["no_helmet_count"]),
            tone="vermilion" if stats["no_helmet_count"] > 0 else "neutral",
        ),
        unsafe_allow_html=True,
    )
    c5.markdown(
        kpi_card(
            "Triple Riding",
            str(stats["triple_riding_count"]),
            f"Other: {stats['other_violations_count']}",
            tone="amber" if stats["triple_riding_count"] > 0 else "neutral",
        ),
        unsafe_allow_html=True,
    )
    c6.markdown(
        kpi_card(
            "Pending Review",
            str(stats["pending_verification"]),
            tone="amber" if stats["pending_verification"] > 0 else "forest",
        ),
        unsafe_allow_html=True,
    )

    if not rows:
        section_header("Jury Demo Quickstart", kicker="STANDBY")
        st.markdown(
            '<div class="civic-mandate">'
            "No violation incidents recorded yet. Launch a <strong>Photo Scan</strong> on curated "
            "<code>VTPAI03</code> frames or start <strong>Live Video</strong> tracking on staged street footage."
            "</div>",
            unsafe_allow_html=True,
        )
        q1, q2, _ = st.columns([1.2, 1.2, 3])
        q1.button(
            "Open Photo Scan",
            type="primary",
            use_container_width=True,
            key="ov_goto_photo",
            on_click=navigate_fn,
            args=("Photo Scan",),
        )
        q2.button(
            "Open Live Video",
            use_container_width=True,
            key="ov_goto_video",
            on_click=navigate_fn,
            args=("Live Video",),
        )
        return

    df = pd.DataFrame(rows)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])

    section_header("Violation & Verification Analytics", kicker="LEDGER")
    ch1, ch2 = st.columns(2)

    with ch1:
        by_type = (
            df.groupby("violation_type", as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values("count", ascending=True)
        )
        cat_colors = {
            "No Helmet": "#D92D20",
            "Triple Riding": "#B45309",
            "Stop-Line Violation": "#175CD3",
            "Wrong-Side Driving": "#475467",
        }
        fig_type = px.bar(
            by_type,
            x="count",
            y="violation_type",
            orientation="h",
            title="Violations by Category",
            color="violation_type",
            color_discrete_map=cat_colors,
            text="count",
        )
        fig_type.update_traces(textposition="outside", cliponaxis=False)
        fig_type.update_layout(showlegend=False, xaxis_title="Incidents", yaxis_title="")
        style_plotly_fig(fig_type, height=270)
        st.plotly_chart(fig_type, use_container_width=True)

    with ch2:
        status_order = ["Approved", "Pending Review", "Plate Unreadable", "Rejected"]
        status_colors = {
            "Approved": "#067647",
            "Pending Review": "#B45309",
            "Plate Unreadable": "#737986",
            "Rejected": "#D92D20",
        }
        counts_map = df["verification_status"].value_counts().to_dict()
        total_cnt = max(1, len(df))
        fig_queue = go.Figure()
        for st_name in status_order:
            cnt = int(counts_map.get(st_name, 0))
            if cnt == 0:
                continue
            pct = cnt / total_cnt * 100.0
            fig_queue.add_trace(
                go.Bar(
                    name=f"{st_name} ({cnt})",
                    y=["Review Queue"],
                    x=[cnt],
                    orientation="h",
                    marker_color=status_colors[st_name],
                    text=f"{cnt} ({pct:.0f}%)",
                    textposition="inside",
                    insidetextanchor="middle",
                )
            )
        fig_queue.update_layout(
            barmode="stack",
            title="Verification Queue Breakdown",
            xaxis_title="Incidents",
            yaxis_title="",
        )
        style_plotly_fig(fig_queue, height=270)
        st.plotly_chart(fig_queue, use_container_width=True)

    timeline = (
        df.assign(bucket=df["timestamp_dt"].dt.strftime("%Y-%m-%d %H:%M"))
        .groupby(["bucket", "violation_type"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    fig_tl = px.bar(
        timeline,
        x="bucket",
        y="count",
        color="violation_type",
        barmode="stack",
        title="Incident Timeline",
        color_discrete_map={
            "No Helmet": "#D92D20",
            "Triple Riding": "#B45309",
            "Stop-Line Violation": "#175CD3",
            "Wrong-Side Driving": "#475467",
        },
    )
    fig_tl.update_layout(xaxis_title="Time Bucket", yaxis_title="Incidents")
    style_plotly_fig(fig_tl, height=250)
    st.plotly_chart(fig_tl, use_container_width=True)

    section_header("Recent Flagged Incidents", kicker="LATEST 5")
    recent_rows = [
        {
            "Event ID": r["event_id"],
            "Vehicle ID": r["vehicle_id"],
            "Violation": r["violation_type"],
            "Registration": r["registration_number"],
            "Status": r["verification_status"],
            "Timestamp": r["timestamp"],
        }
        for r in rows[:5]
    ]
    st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)


def render_photo_tab(
    engine: Any,
    save_uploaded_file_fn: Callable[[Any, str], Path],
    clear_staged_uploads_fn: Callable[..., int],
    safe_delete_file_fn: Callable[[str | Path, Path], bool],
    videos_dir: Path | None = None,
) -> None:
    """Render Photo Upload / Sample Traffic Photo multi-model inspection workbench."""
    vdir = videos_dir or VIDEOS_DIR
    section_header("Photo Scan & Multi-Model Evidence Extraction", kicker="STATIC FRAME")
    left, right = st.columns([1.05, 2.15])

    with left:
        photo_source = st.radio(
            "Photo Source",
            ["Sample Traffic Photos", "Upload Photos"],
            key="photo_source_radio",
        )
        cam_id = str(st.session_state.get("photo_cam_id", CAMERA_ID))
        conf_thresh = float(st.session_state.get("photo_conf", CONFIDENCE_THRESHOLD))
        low_light_mode = str(st.session_state.get("photo_low_light_mode", "Auto"))
        privacy_blur = bool(st.session_state.get("photo_privacy_blur", True))
        save_to_db = bool(st.session_state.get("photo_save_db", True))

        st.info(
            f"**Automated Scan Active**\n\n"
            f"- Trigger: Auto-run on upload/select\n"
            f"- Confidence: `{conf_thresh:.2f}` · Low-Light: `{low_light_mode}`\n"
            f"- Privacy Blur: `{'ON' if privacy_blur else 'OFF'}` · Auto-Save: `{'ON' if save_to_db else 'OFF'}`"
        )
        with st.expander("Advanced Overrides", expanded=False):
            cam_id = st.text_input("Camera ID", value=CAMERA_ID, key="photo_cam_id")
            conf_thresh = st.slider(
                "Detection Confidence",
                0.20,
                0.80,
                float(CONFIDENCE_THRESHOLD),
                0.05,
                key="photo_conf",
            )
            low_light_mode = st.selectbox(
                "Low-Light Mode",
                ["Auto", "Force On", "Force Off"],
                key="photo_low_light_mode",
                help="Auto detects dim scenes and applies LAB CLAHE + Gamma 1.4 automatically.",
            )
            privacy_blur = st.toggle(
                "Privacy Blur (Bystanders)",
                value=True,
                key="photo_privacy_blur",
            )
            save_to_db = st.toggle(
                "Save Violations to Database",
                value=True,
                help="Persist detected violations, evidence images, and plate crops to Records & Evidence.",
                key="photo_save_db",
            )

    target_paths: list[Path] = []
    with right:
        if photo_source == "Upload Photos":
            uploader_key = f"photo_multi_uploader_{st.session_state.get('photo_uploader_nonce', 0)}"
            uploads = st.file_uploader(
                "Upload Traffic Photo(s) (JPG / PNG / WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key=uploader_key,
            )
            if uploads:
                for up in uploads:
                    target_paths.append(save_uploaded_file_fn(up, "uploads"))
                st.success(f"Staged {len(target_paths)} photo(s) ready for detection.")
        else:
            active_viol_dir = Path("sample_uploads/active_violations")
            split_options = ["test", "valid", "train"]
            split_labels = {
                "active_violations": "Verified Active Violations (Curated)",
                "test": "Test Set (42 real photos)",
                "valid": "Validation Set (64 real photos)",
                "train": "Training Set (681 real photos)",
            }
            if active_viol_dir.is_dir() and any(active_viol_dir.glob("*.jpg")):
                split_options.insert(0, "active_violations")

            split_choice = st.selectbox(
                "Dataset Split",
                split_options,
                format_func=lambda s: split_labels[s],
                key="photo_split_select",
            )
            if split_choice == "active_violations":
                sample_dir = active_viol_dir
            else:
                sample_dir = DATASET_DIR / split_choice / "images"
                if not sample_dir.is_dir():
                    sample_dir = BENCHMARK_TEST_DIR / "images"

            sample_photos = (
                sorted(
                    p
                    for p in sample_dir.glob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                )
                if sample_dir.is_dir()
                else []
            )
            if not sample_photos:
                st.warning(f"No sample photos found in {sample_dir}.")
            else:
                sync_split_photo_selection(st.session_state, sample_photos)
                chosen = st.multiselect(
                    "Choose Sample Traffic Photo(s)",
                    sample_photos,
                    default=[],
                    placeholder="Choose one or more photos from this split...",
                    format_func=lambda p: p.name,
                    key="photo_sample_select",
                )
                target_paths.extend(chosen)

        if not target_paths:
            st.info("Select one or more photos above (or upload your own) to run detection.")

        if target_paths:
            if len(target_paths) == 1:
                st.image(
                    str(target_paths[0]),
                    caption=f"Selected Input — {target_paths[0].name}",
                    use_container_width=True,
                )
            else:
                st.caption(
                    f"Selected {len(target_paths)} photos: "
                    + ", ".join(p.name for p in target_paths[:5])
                    + ("..." if len(target_paths) > 5 else "")
                )

            photo_sig = (
                tuple(str(p) for p in target_paths),
                cam_id.strip() or CAMERA_ID,
                float(conf_thresh),
                low_light_mode,
                bool(privacy_blur),
                bool(save_to_db),
            )
            if should_auto_run_signature(st.session_state, "auto_photo_sig", photo_sig):
                results_batch: list[dict] = []
                with st.spinner(
                    f"Auto-analyzing {len(target_paths)} photo(s)..."
                ):
                    for img_p in target_paths:
                        res = process_single_image(
                            img_p,
                            camera_id=cam_id.strip() or CAMERA_ID,
                            conf_threshold=float(conf_thresh),
                            low_light=_resolve_photo_low_light(img_p, low_light_mode),
                            privacy_blur=privacy_blur,
                            save_to_db=save_to_db,
                            engine=engine,
                        )
                        results_batch.append(res)
                st.session_state["photo_results"] = results_batch

            if photo_source == "Upload Photos":
                if st.button("Clear Staged Uploads", key="del_uploaded_photos"):
                    removed_files = clear_staged_uploads_fn()
                    st.session_state.pop("auto_photo_sig", None)
                    st.success(f"Deleted {removed_files} uploaded photo(s).")
                    st.rerun()

    results_list = st.session_state.get("photo_results") or []
    if not results_list:
        return

    res_hdr_l, res_hdr_r = st.columns([4, 1.2])
    with res_hdr_l:
        section_header("Detection Results", kicker=f"{len(results_list)} PHOTO(S)")
    if res_hdr_r.button(
        "Clear Photo Results", key="clear_photo_results", use_container_width=True
    ):
        for r in results_list:
            if r.get("annotated_path"):
                safe_delete_file_fn(r["annotated_path"], vdir)
        st.session_state.pop("photo_results", None)
        st.rerun()

    for idx, res in enumerate(results_list):
        if len(results_list) > 1:
            st.markdown(f"#### Photo {idx + 1}: `{res['source_name']}`")

        viol_cnt = len(res["violations"])
        if viol_cnt > 0:
            v_types = ", ".join(sorted({v["violation_type"] for v in res["violations"]}))
            st.markdown(
                f'<div class="civic-banner-alert">ALERT — {viol_cnt} Violation(s) Flagged ({html.escape(v_types)})</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="civic-banner-ok">CLEAR — No Violations Detected in Frame</div>',
                unsafe_allow_html=True,
            )

        counts = res.get("class_counts", {})
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.markdown(kpi_card("Vehicles", str(res["total_vehicles"])), unsafe_allow_html=True)
        m2.markdown(
            kpi_card("Motorcycles", str(res["total_motorcycles"])),
            unsafe_allow_html=True,
        )
        m3.markdown(
            kpi_card("Helmets", str(counts.get("helmet", 0)), tone="forest"),
            unsafe_allow_html=True,
        )
        m4.markdown(
            kpi_card("Plates", str(counts.get("license_plate", 0)), tone="cobalt"),
            unsafe_allow_html=True,
        )
        m5.markdown(
            kpi_card(
                "Violations",
                str(viol_cnt),
                "Saved to DB" if res.get("saved_to_db") else "Preview Only",
                tone="vermilion" if viol_cnt > 0 else "forest",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height: 0.65rem'></div>", unsafe_allow_html=True)

        orig_col, ann_col = st.columns(2)
        with orig_col:
            st.markdown("**Original Frame**")
            if Path(res["original_path"]).is_file():
                st.image(res["original_path"], use_container_width=True)
        with ann_col:
            st.markdown("**Annotated Evidence Frame**")
            ann_path = Path(res["annotated_path"])
            if ann_path.is_file():
                st.image(str(ann_path), use_container_width=True)
                st.download_button(
                    "Download Annotated Photo (.jpg)",
                    data=ann_path.read_bytes(),
                    file_name=f"detected_{Path(res['source_name']).stem}.jpg",
                    mime="image/jpeg",
                    key=f"dl_photo_{idx}_{ann_path.name}",
                )

        previews = res.get("plate_previews") or []
        if previews:
            st.markdown("**Extracted Number Plates**")
            cols = st.columns(min(4, len(previews)))
            for p_idx, pv in enumerate(previews):
                with cols[p_idx % len(cols)]:
                    if pv.get("crop_jpeg_bytes"):
                        st.image(pv["crop_jpeg_bytes"], use_container_width=True)
                    st.markdown(
                        f"{html.escape(pv['label'])} · {plate_chip_html(pv['plate_text'])} "
                        f"<span class='civic-mono' style='font-size:0.75rem;color:#525866;'>({pv['ocr_confidence']:.0%})</span>",
                        unsafe_allow_html=True,
                    )

        if res.get("detections"):
            st.markdown("**Vehicle & Violation Breakdown**")
            st.dataframe(
                pd.DataFrame(res["detections"]), use_container_width=True, hide_index=True
            )
        elif counts:
            nonzero = [{"Class": k, "Count": v} for k, v in counts.items() if v > 0]
            if nonzero:
                st.markdown("**Detected Object Counts**")
                st.dataframe(pd.DataFrame(nonzero), use_container_width=True, hide_index=True)


def _render_video_run_panel(run_id: int, status_info: dict, job_manager: Any) -> None:
    """Render video job progress, live feed / final H.264 playback, and violation ticker."""
    section_header(
        f"Run #{run_id} — {status_info['video_name']}",
        kicker="TELEMETRY",
        right_html=status_badge_html(status_info["status"].upper()),
    )

    progress_val = max(0.0, min(1.0, float(status_info.get("progress") or 0.0)))
    st.progress(progress_val)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(
        kpi_card(
            "Frames",
            f"{status_info['processed_frames']} / {status_info['total_frames'] or '?'}",
        ),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card("Processing FPS", f"{status_info['processing_fps']:.2f}", tone="cobalt"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card("Vehicles", str(status_info["total_vehicles"])),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card("Motorcycles", str(status_info["total_motorcycles"])),
        unsafe_allow_html=True,
    )
    k5.markdown(
        kpi_card(
            "Violations",
            str(status_info["total_violations"]),
            tone="vermilion" if status_info["total_violations"] > 0 else "neutral",
        ),
        unsafe_allow_html=True,
    )

    status = status_info["status"]
    err = status_info.get("error_message") or job_manager.get_last_error()
    if status == "failed" and err:
        st.error(f"Video job failed: {err}")

    st.markdown("<div style='height: 0.65rem'></div>", unsafe_allow_html=True)
    prev_col, feed_col = st.columns([1.6, 1])
    with prev_col:
        preview_bytes = job_manager.get_latest_preview_jpeg()
        if status == "running":
            st.markdown("**Live Annotated Feed**")
            if preview_bytes:
                st.image(preview_bytes, use_container_width=True)
            else:
                st.info("Initializing models and reading initial frames...")
        else:
            out_path = status_info.get("output_video_path")
            if out_path and Path(out_path).is_file():
                st.markdown("**Annotated Output Video (H.264)**")
                st.video(out_path)
                st.download_button(
                    "Download Annotated Video (.mp4)",
                    data=_deferred_file_bytes(out_path),
                    file_name=Path(out_path).name,
                    mime="video/mp4",
                    key=f"dl_video_run_{run_id}",
                )
            elif preview_bytes:
                st.image(preview_bytes, caption="Last Processed Frame", use_container_width=True)

    with feed_col:
        st.markdown("**Live Violation Ticker**")
        recent = job_manager.get_recent_events()
        if recent:
            ticker_rows = [
                {
                    "Event": ev["event_id"],
                    "Vehicle": ev["vehicle_id"],
                    "Violation": ev["violation_type"],
                    "Plate": ev["registration_number"],
                }
                for ev in recent
            ]
            st.dataframe(pd.DataFrame(ticker_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No violations flagged in this run yet.")


@st.fragment(run_every=1.0)
def _render_live_video_monitor_polling(run_id: int, job_manager: Any) -> None:
    status_info = job_manager.get_status(run_id)
    if not status_info:
        return
    if status_info["status"] != "running" and not job_manager.is_running():
        st.rerun(scope="app")
    _render_video_run_panel(run_id, status_info, job_manager)


def render_video_tab(
    engine: Any,
    job_manager: Any,
    save_uploaded_file_fn: Callable[[Any, str], Path],
    clear_staged_uploads_fn: Callable[..., int],
    videos_dir: Path | None = None,
) -> None:
    """Render Live Video Monitoring with sample selector, Frame-1 calibration, and live polling."""
    vdir = videos_dir or VIDEOS_DIR
    section_header("Live Video Monitoring & ByteTrack Pipeline", kicker="STREAM ENGINE")
    is_running = job_manager.is_running()

    src_col_l, src_col_r = st.columns([1.05, 2.15])
    with src_col_l:
        video_source = st.radio(
            "Video Source",
            ["Sample Traffic Videos", "Upload Video"],
            disabled=is_running,
            key="vid_source_radio",
        )

    video_path: Path | None = None
    with src_col_r:
        if video_source == "Sample Traffic Videos":
            sample_videos = discover_sample_videos(vdir)
            if sample_videos:
                if (
                    "vid_sample_select" in st.session_state
                    and st.session_state["vid_sample_select"] is not None
                    and st.session_state["vid_sample_select"] not in sample_videos
                ):
                    st.session_state["vid_sample_select"] = None
                video_path = st.selectbox(
                    "Choose Staged Traffic Video",
                    sample_videos,
                    index=None,
                    placeholder="Choose a sample traffic video...",
                    format_func=lambda p: p.name,
                    disabled=is_running,
                    key="vid_sample_select",
                )
            else:
                st.info("No reference traffic videos found in `data/videos/`.")
                if st.button(
                    "Generate Synthetic Test Clip",
                    disabled=is_running,
                    key="vid_gen_synth_btn",
                ):
                    synth_path = vdir / "synthetic_test_clip.mp4"
                    generate_synthetic_test_video(synth_path, num_frames=40, fps=10.0)
                    st.success(f"Generated `{synth_path.name}`.")
                    st.rerun()
        else:
            uploader_key = (
                f"video_single_uploader_{st.session_state.get('video_uploader_nonce', 0)}"
            )
            uploaded_video = st.file_uploader(
                "Upload Traffic Video (MP4 / AVI / MOV / MKV)",
                type=["mp4", "avi", "mov", "mkv"],
                accept_multiple_files=False,
                disabled=is_running,
                key=uploader_key,
            )
            if uploaded_video is not None:
                video_path = save_uploaded_file_fn(uploaded_video, "video_uploads")
                st.session_state["last_video_path"] = str(video_path)
            elif st.session_state.get("last_video_path") and Path(
                st.session_state["last_video_path"]
            ).is_file():
                video_path = Path(st.session_state["last_video_path"])

    low_light_mode = str(st.session_state.get("vid_low_light_mode", "Auto"))
    if video_path is not None and video_path.is_file():
        cal_frame, cal_meta = get_cached_calibration_frame(
            str(video_path), video_path.stat().st_mtime_ns, False
        )
        auto_low_light = is_low_light_frame(cal_frame) if cal_frame is not None else False
        low_light = (
            True
            if low_light_mode == "Force On"
            else (False if low_light_mode == "Force Off" else auto_low_light)
        )
        if low_light and cal_frame is not None:
            cal_frame, cal_meta = get_cached_calibration_frame(
                str(video_path), video_path.stat().st_mtime_ns, True
            )
    else:
        cal_frame, cal_meta = (None, {})
        low_light = low_light_mode == "Force On"

    opt_fps, opt_every = select_optimal_video_fps(
        float(cal_meta.get("native_fps", TARGET_ANALYSIS_FPS)) if cal_meta else float(TARGET_ANALYSIS_FPS),
        int(cal_meta.get("total_frames", 0)) if cal_meta else 0,
    )

    left, right = st.columns([1.05, 2.15])
    stop_line_y: int | None = None
    permitted_dir: str | None = None
    red_light_active = True

    with left:
        cam_id = str(st.session_state.get("vid_cam_id", CAMERA_ID))
        conf_thresh = float(st.session_state.get("vid_conf_slider", CONFIDENCE_THRESHOLD))
        fps_mode = str(st.session_state.get("vid_fps_mode", "Auto"))
        privacy_blur = bool(st.session_state.get("vid_privacy_blur", True))
        every_frame = True if fps_mode == "Every-Frame" else (opt_every if fps_mode == "Auto" else False)
        target_fps = (
            float(st.session_state.get("vid_target_fps", opt_fps))
            if fps_mode == "Custom FPS"
            else opt_fps
        )

        st.info(
            f"**Automated Video Monitor**\n\n"
            f"- Trigger: Auto-start on video select/upload\n"
            f"- Confidence: `{conf_thresh:.2f}` · FPS: `{'Every-Frame' if every_frame else f'{target_fps:.0f} FPS'}`\n"
            f"- Low-Light: `{'ON (Auto)' if (low_light_mode == 'Auto' and low_light) else low_light_mode}` · Privacy Blur: `{'ON' if privacy_blur else 'OFF'}`"
        )
        with st.expander("Advanced Overrides", expanded=False):
            cam_id = st.text_input("Camera ID", value=CAMERA_ID, key="vid_cam_id")
            conf_thresh = st.slider(
                "Detection Confidence",
                min_value=0.25,
                max_value=0.75,
                value=float(CONFIDENCE_THRESHOLD),
                step=0.05,
                key="vid_conf_slider",
            )
            fps_mode = st.selectbox(
                "Analysis FPS Mode",
                ["Auto", "Every-Frame", "Custom FPS"],
                key="vid_fps_mode",
            )
            custom_fps_val = st.slider(
                "Custom Analysis FPS",
                min_value=1,
                max_value=30,
                value=int(TARGET_ANALYSIS_FPS),
                step=1,
                disabled=(fps_mode != "Custom FPS"),
                key="vid_target_fps",
            )
            every_frame = (
                True
                if fps_mode == "Every-Frame"
                else (opt_every if fps_mode == "Auto" else False)
            )
            target_fps = float(custom_fps_val) if fps_mode == "Custom FPS" else opt_fps
            low_light_mode = st.selectbox(
                "Low-Light Mode",
                ["Auto", "Force On", "Force Off"],
                key="vid_low_light_mode",
            )
            privacy_blur = st.toggle(
                "Privacy Blur (Bystanders)",
                value=True,
                key="vid_privacy_blur",
            )

            if cal_frame is not None and cal_meta:
                fh = cal_meta["height"]
                st.divider()
                st.markdown("**Frame-1 Trajectory Calibration**")
                enable_stop_line = st.checkbox(
                    "Enable Stop-Line Violation Check",
                    value=False,
                    key="vid_enable_stopline",
                )
                if enable_stop_line:
                    max_y = max(1, fh - 1)
                    if "vid_stopline_y" in st.session_state:
                        st.session_state["vid_stopline_y"] = max(
                            0, min(int(st.session_state["vid_stopline_y"]), max_y)
                        )
                    stop_line_y = st.slider(
                        "Stop-Line Y (px)",
                        min_value=0,
                        max_value=max_y,
                        value=int(fh * 0.65),
                        step=2,
                        key="vid_stopline_y",
                    )
                dir_choice = st.selectbox(
                    "Permitted Traffic Direction",
                    ["Disabled", "down", "up", "left", "right"],
                    key="vid_permitted_dir",
                )
                permitted_dir = None if dir_choice == "Disabled" else dir_choice
                red_light_active = st.toggle(
                    "Assume Red Signal (when signal lamp not visible)",
                    value=True,
                    key="vid_red_light",
                )

    with right:
        if video_path is None:
            st.info(
                "Select a sample traffic video above (or upload your own) to preview Frame-1 and start analysis."
            )
        elif cal_frame is not None and cal_meta:
            fw, fh = cal_meta["width"], cal_meta["height"]
            st.caption(
                f"Staged `{video_path.name}` · Calibrated Frame: {fw}×{fh}px · "
                f"{cal_meta['native_fps']:.1f} FPS · {cal_meta['total_frames']} frames"
            )
            cal_preview = draw_annotations(
                cal_frame,
                [],
                stop_line_y=stop_line_y,
                permitted_direction=permitted_dir,
            )
            st.image(
                cv2.cvtColor(cal_preview, cv2.COLOR_BGR2RGB),
                caption="Frame-1 Calibration Preview (1:1 with Processing Resolution)",
                use_container_width=True,
            )

            vid_sig = (
                str(video_path),
                int(cal_meta.get("total_frames", 0)),
                cam_id.strip() or CAMERA_ID,
                float(conf_thresh),
                bool(every_frame),
                float(target_fps),
                bool(low_light),
                bool(privacy_blur),
                stop_line_y,
                permitted_dir,
                bool(red_light_active),
            )
            if not is_running and should_auto_run_signature(st.session_state, "auto_video_sig", vid_sig):
                run_id = job_manager.start_video_job(
                    video_path=video_path,
                    camera_id=cam_id.strip() or CAMERA_ID,
                    target_analysis_fps=float(target_fps),
                    every_frame=every_frame,
                    conf_threshold=float(conf_thresh),
                    low_light=low_light,
                    privacy_blur=privacy_blur,
                    stop_line_y=stop_line_y,
                    permitted_direction=permitted_dir,
                    red_light_active=red_light_active,
                )
                st.session_state["active_video_run_id"] = run_id
                st.rerun()

            btn_cols = st.columns([1.2, 1.2] if video_source == "Upload Video" else [1.5, 1.5])
            if btn_cols[0].button(
                "Stop / Cancel Job",
                disabled=not is_running,
                key="vid_cancel_btn",
            ):
                job_manager.cancel()
                st.warning("Cancellation requested...")

            if video_source == "Upload Video" and btn_cols[1].button(
                "Delete Staged Video",
                disabled=is_running,
                key="vid_delete_btn",
            ):
                removed = clear_staged_uploads_fn(
                    subdir="video_uploads",
                    nonce_key="video_uploader_nonce",
                    result_keys=("last_video_path", "auto_video_sig"),
                )
                st.success(f"Deleted {removed} staged video(s).")
                st.rerun()
        else:
            st.error(
                f"Could not decode `{video_path.name}`. The video file may be corrupt or use an unsupported codec."
            )
            if video_source == "Upload Video" and st.button(
                "Delete Staged Video",
                disabled=is_running,
                key="vid_corrupt_delete_btn",
            ):
                removed = clear_staged_uploads_fn(
                    subdir="video_uploads",
                    nonce_key="video_uploader_nonce",
                    result_keys=("last_video_path",),
                )
                st.success(f"Deleted {removed} staged video(s).")
                st.rerun()

    active_run_id = st.session_state.get("active_video_run_id") or job_manager.get_active_run_id()
    if active_run_id is not None:
        status_info = job_manager.get_status(active_run_id)
        if status_info:
            if is_running or status_info["status"] == "running":
                _render_live_video_monitor_polling(active_run_id, job_manager)
            else:
                _render_video_run_panel(active_run_id, status_info, job_manager)

    st.divider()
    section_header(
        "Processed Videos (Full Runs)",
        "Replay and download full annotated traffic videos from completed or cancelled runs.",
    )
    with get_session(engine) as s:
        saved_runs = [
            r
            for r in list_processing_runs(s)[:30]
            if r.get("output_video_path") and Path(r["output_video_path"]).is_file()
        ]
    if not saved_runs:
        st.info("No full processed videos saved yet. Run a video above to generate one.")
    else:
        chosen_run = st.selectbox(
            "Select a Processed Video",
            saved_runs,
            index=None,
            placeholder="Choose a processed run to watch or download...",
            format_func=lambda r: (
                f"Run #{r['run_id']} · {r['video_name']} "
                f"({r['status']}, {r['total_violations']} violations, {r['processing_fps']:.1f} FPS)"
            ),
            key="vid_processed_history_select",
        )
        if chosen_run is not None:
            out_p = Path(chosen_run["output_video_path"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Frames", f"{chosen_run['processed_frames']}/{chosen_run['total_frames']}")
            m2.metric("Vehicles", chosen_run["total_vehicles"])
            m3.metric("Motorcycles", chosen_run["total_motorcycles"])
            m4.metric("Violations", chosen_run["total_violations"])
            st.video(str(out_p))
            st.download_button(
                "Download Full Annotated Video",
                data=_deferred_file_bytes(out_p),
                file_name=out_p.name,
                mime="video/mp4",
                key=f"dl_history_vid_{chosen_run['run_id']}",
            )
