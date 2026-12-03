"""Forensic ledger, evidence inspection, human-in-the-loop triage, and evaluation views."""

import html
import json
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from datetime import time as dt_time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.config import (
    BENCHMARK_TEST_DIR,
    DATA_DIR,
    RETENTION_DAYS,
    VIDEOS_DIR,
)
from app.dashboard.theme import (
    kpi_card,
    plate_chip_html,
    section_header,
    status_badge_html,
)
from app.db.database import (
    PUBLIC_EXPORT_COLUMNS,
    delete_violation,
    delete_violations,
    get_dashboard_stats,
    get_evaluation_metrics,
    get_repeat_offender_counts,
    get_session,
    get_violation_detail,
    list_processing_runs,
    list_violations,
    purge_old_evidence,
    reset_all_records,
    sanitize_dataframe_for_csv,
    submit_verification,
)
from app.vision.processor import run_dataset_benchmark


def local_date_range_to_utc(dates: Sequence[date]) -> tuple[datetime | None, datetime | None]:
    """Convert UI local calendar date bounds to naive UTC datetimes matching DB timestamps."""
    date_from = (
        datetime.combine(dates[0], dt_time.min).astimezone().astimezone(UTC).replace(tzinfo=None)
        if len(dates) >= 1
        else None
    )
    date_to = (
        datetime.combine(dates[1], dt_time.max).astimezone().astimezone(UTC).replace(tzinfo=None)
        if len(dates) >= 2
        else None
    )
    return date_from, date_to


def render_records_tab(engine: Any, clear_zip_cache_fn: Callable[[], None]) -> None:
    """Render searchable Violation Records ledger with isolated bulk deletion."""
    with get_session(engine) as s:
        all_rows = list_violations(s)
        repeats = get_repeat_offender_counts(s)

    cameras = sorted({r["camera_id"] for r in all_rows})
    vtypes = sorted({r["violation_type"] for r in all_rows})
    type_opts = ["All"] + vtypes
    cam_opts = ["All"] + cameras
    if st.session_state.get("rec_filter_type") not in type_opts:
        st.session_state["rec_filter_type"] = "All"
    if st.session_state.get("rec_filter_cam") not in cam_opts:
        st.session_state["rec_filter_cam"] = "All"

    section_header("Violation Records Ledger", kicker="SEARCH & EXPORT")
    f1, f2, f3, f4, f5 = st.columns(5)
    f_type = f1.selectbox("Violation Type", type_opts, key="rec_filter_type")
    f_status = f2.selectbox(
        "Verification Status",
        ["All", "Pending Review", "Approved", "Rejected", "Plate Unreadable"],
        key="rec_filter_status",
    )
    f_cam = f3.selectbox("Camera ID", cam_opts, key="rec_filter_cam")
    f_plate = f4.text_input("Registration Search", placeholder="e.g. MH10", key="rec_filter_plate")
    f_dates = f5.date_input("Date Range", value=(), key="rec_filter_dates")

    date_from, date_to = local_date_range_to_utc(f_dates)

    with get_session(engine) as s:
        filtered = list_violations(
            s,
            violation_type=f_type,
            verification_status=f_status,
            camera_id=f_cam,
            registration_number=f_plate,
            date_from=date_from,
            date_to=date_to,
        )

    st.markdown(
        f"<div style='margin:0.2rem 0 0.65rem 0;'>"
        f"{status_badge_html(f'Showing {len(filtered)} of {len(all_rows)} incidents')}"
        f"</div>",
        unsafe_allow_html=True,
    )

    if not filtered:
        st.info("No violation records match the active filters.")
        return

    df_export = pd.DataFrame(filtered)[PUBLIC_EXPORT_COLUMNS]
    display_rows = []
    for r in filtered:
        plate = r["registration_number"]
        rep_cnt = repeats.get(plate, 0)
        plate_disp = f"{plate} (REPEAT {rep_cnt}x)" if rep_cnt >= 2 else plate
        display_rows.append(
            {
                "Event ID": r["event_id"],
                "Vehicle ID": r["vehicle_id"],
                "Type": r["vehicle_type"],
                "Violation": r["violation_type"],
                "Registration": plate_disp,
                "OCR Conf": f"{r['ocr_confidence']:.0%}",
                "Det Conf": f"{r['confidence_score']:.0%}",
                "Camera": r["camera_id"],
                "Timestamp": r["timestamp"],
                "Status": r["verification_status"],
            }
        )

    st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)

    d1, d2, _ = st.columns([1.4, 1.4, 3.2])
    safe_csv_df = sanitize_dataframe_for_csv(df_export)
    d1.download_button(
        "Download CSV",
        data=safe_csv_df.to_csv(index=False).encode("utf-8"),
        file_name="traffic_violations.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download JSON",
        data=df_export.to_json(orient="records", indent=2).encode("utf-8"),
        file_name="traffic_violations.json",
        mime="application/json",
        use_container_width=True,
    )

    with st.expander("Manage & Delete Records", expanded=False):
        del_c1, del_c2 = st.columns([2, 1.2])
        visible_ids = [r["event_id"] for r in filtered]
        with del_c1:
            picked_ids = st.multiselect(
                "Select Event ID(s) to Delete",
                visible_ids,
                key="records_del_select",
            )
            if st.button("Delete Selected", disabled=not picked_ids, key="records_del_selected_btn"):
                with get_session(engine) as s:
                    cnt = delete_violations(s, event_ids=picked_ids, allowed_root=DATA_DIR)
                clear_zip_cache_fn()
                st.success(f"Deleted {cnt} violation record(s).")
                st.rerun()
        with del_c2:
            confirm_all = st.checkbox(
                f"Confirm delete all {len(visible_ids)} filtered",
                key="records_del_all_confirm",
            )
            if st.button(
                "Delete All Filtered",
                disabled=not confirm_all,
                key="records_del_all_btn",
            ):
                with get_session(engine) as s:
                    cnt = delete_violations(s, event_ids=visible_ids, allowed_root=DATA_DIR)
                clear_zip_cache_fn()
                st.success(f"Deleted {cnt} filtered violation record(s).")
                st.rerun()


def render_evidence_tab(
    engine: Any,
    cached_zip_fn: Callable[[str, str, str, str, str, str], bytes],
    clear_zip_cache_fn: Callable[[], None],
) -> None:
    """Render forensic evidence bundle inspection, video clip playback, and ZIP export."""
    section_header("Forensic Evidence Gallery", kicker="CASE FILES")
    with get_session(engine) as s:
        rows = list_violations(s)
        repeats = get_repeat_offender_counts(s)

    if not rows:
        st.info(
            "No captured evidence yet. Analyze a traffic photo or video with database saving enabled."
        )
        return

    row_by_id = {r["event_id"]: r for r in rows}
    event_ids = list(row_by_id.keys())
    if st.session_state.get("ev_incident_select") not in row_by_id:
        st.session_state["ev_incident_select"] = event_ids[0]
    event_id = st.selectbox(
        "Select Incident",
        event_ids,
        format_func=lambda eid: (
            f"{eid} — {row_by_id[eid]['violation_type']} — "
            f"{row_by_id[eid]['vehicle_id']} ({row_by_id[eid]['registration_number']})"
        ),
        key="ev_incident_select",
    )

    with get_session(engine) as s:
        detail = get_violation_detail(s, event_id)
    if detail is None:
        st.warning(f"Incident `{event_id}` no longer exists.")
        return

    viol = detail["violation"]
    ev = detail["evidence"] or {}
    plate = viol["registration_number"]
    rep_cnt = repeats.get(plate, 0)
    zip_bytes = cached_zip_fn(
        event_id,
        viol["verification_status"],
        plate,
        viol["timestamp"],
        ev.get("image_path") or "",
        ev.get("video_sha256") or "",
    )

    hdr_l, hdr_r = st.columns([3.0, 1.5])
    with hdr_l:
        st.markdown(
            f'<div class="civic-case-bar">'
            f'<div><span class="civic-mono" style="font-weight:600;">{html.escape(viol["event_id"])}</span> · '
            f'<span class="civic-mono">{html.escape(viol["vehicle_id"])}</span> · '
            f'<strong>{html.escape(viol["violation_type"])}</strong> · '
            f'Camera <span class="civic-mono">{html.escape(viol["camera_id"])}</span> · '
            f'<span class="civic-mono" style="color:#525866;">{html.escape(viol["timestamp"])}</span></div>'
            f'<div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">'
            f'{plate_chip_html(plate, repeat_count=rep_cnt)} {status_badge_html(viol["verification_status"])}'
            f"</div></div>",
            unsafe_allow_html=True,
        )
    with hdr_r:
        st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "Download Bundle (.zip)",
            data=zip_bytes,
            file_name=f"{event_id}_evidence.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
            key=f"ev_dl_zip_{event_id}",
        )

    m1, m2, m3 = st.columns(3)
    m1.markdown(
        kpi_card("Detection Conf", f"{viol['confidence_score']:.1%}"),
        unsafe_allow_html=True,
    )
    m2.markdown(
        kpi_card("Detected Plate", plate, tone="cobalt" if plate != "Not Recognized" else "neutral"),
        unsafe_allow_html=True,
    )
    m3.markdown(
        kpi_card("OCR Conf", f"{viol['ocr_confidence']:.1%}"),
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Annotated Evidence Frame**")
        img_p = ev.get("image_path")
        if img_p and Path(img_p).is_file():
            st.image(img_p, use_container_width=True)
        else:
            st.warning("Annotated image unavailable.")
    with c2:
        st.markdown("**Raw Original Frame**")
        raw_p = ev.get("raw_image_path")
        if raw_p and Path(raw_p).is_file():
            st.image(raw_p, use_container_width=True)
        else:
            st.caption("Raw frame not stored for this record.")

    p_col, v_col = st.columns([1, 2])
    with p_col:
        st.markdown("**Number Plate Crop**")
        crop_p = ev.get("number_plate_crop")
        if crop_p and Path(crop_p).is_file():
            st.image(crop_p, use_container_width=True)
        else:
            st.caption("Plate crop unavailable / Not Recognized.")
    with v_col:
        st.markdown("**Violation Video Clip (H.264)**")
        vid_p = ev.get("video_path")
        if vid_p and Path(vid_p).is_file():
            st.video(vid_p)
        else:
            st.caption("Video clip not available (e.g., single-image snapshot).")

    with st.expander("Delete This Incident", expanded=False):
        g_del1, g_del2 = st.columns([2, 1])
        confirm_ev_del = g_del1.checkbox(
            f"Confirm permanent deletion of {event_id} and its evidence files",
            key=f"ev_del_confirm_{event_id}",
        )
        if g_del2.button(
            "Delete Incident",
            disabled=not confirm_ev_del,
            key=f"ev_del_btn_{event_id}",
            use_container_width=True,
        ):
            with get_session(engine) as s:
                delete_violation(s, event_id, allowed_root=DATA_DIR)
            clear_zip_cache_fn()
            st.success(f"Deleted {event_id}.")
            st.rerun()


def render_verification_tab(engine: Any, clear_zip_cache_fn: Callable[[], None]) -> None:
    """Render the Prev/Next Human-in-the-Loop Forensic Triage Desk."""
    section_header("Human-in-the-Loop Verification Triage", kicker="OVERSIGHT DESK")
    st.markdown(
        '<div class="civic-mandate">'
        "<strong>Authorized Human Oversight Mandate:</strong> This system flags potential violations "
        "and organizes evidence only; it never automatically issues fines or determines legal guilt."
        "</div>",
        unsafe_allow_html=True,
    )

    flash_msg = st.session_state.pop("ver_flash_msg", None)
    if flash_msg:
        st.success(flash_msg)

    qf_col, _ = st.columns([2.4, 1.6])
    with qf_col:
        queue_filter = st.radio(
            "Queue Filter",
            ["Pending Review", "All", "Approved", "Rejected", "Plate Unreadable"],
            horizontal=True,
            key="ver_queue_filter",
        )

    with get_session(engine) as s:
        rows = list_violations(s, verification_status=queue_filter)

    if not rows:
        st.session_state.pop("verify_event_id", None)
        st.session_state.pop("ver_jump_select", None)
        st.success(f"No incidents currently in `{queue_filter}`.")
        return

    row_by_id = {r["event_id"]: r for r in rows}
    event_ids = list(row_by_id.keys())
    labels_by_id = {
        r["event_id"]: (
            f"{r['event_id']} | {r['violation_type']} | "
            f"{r['vehicle_id']} | {r['registration_number']}"
        )
        for r in rows
    }

    cur_id = st.session_state.get("verify_event_id")
    if cur_id not in row_by_id:
        last_idx = int(st.session_state.get("verify_last_idx", 0))
        cur_idx = max(0, min(last_idx, len(event_ids) - 1))
        cur_id = event_ids[cur_idx]
    else:
        cur_idx = event_ids.index(cur_id)

    st.session_state["verify_event_id"] = cur_id
    st.session_state["verify_last_idx"] = cur_idx
    if st.session_state.get("ver_jump_select") != cur_id:
        st.session_state["ver_jump_select"] = cur_id

    def _step(delta: int) -> None:
        nxt_idx = max(0, min(cur_idx + delta, len(event_ids) - 1))
        nxt_id = event_ids[nxt_idx]
        st.session_state["verify_event_id"] = nxt_id
        st.session_state["verify_last_idx"] = nxt_idx
        st.session_state["ver_jump_select"] = nxt_id

    def _on_jump() -> None:
        sel = st.session_state.get("ver_jump_select")
        if isinstance(sel, str) and sel in row_by_id:
            st.session_state["verify_event_id"] = sel
            st.session_state["verify_last_idx"] = event_ids.index(sel)
        elif isinstance(sel, str) and "|" in sel:
            candidate = sel.split("|", 1)[0].strip()
            if candidate in row_by_id:
                st.session_state["verify_event_id"] = candidate
                st.session_state["verify_last_idx"] = event_ids.index(candidate)

    nav_prev, nav_pos, nav_next, nav_jump = st.columns([0.9, 1.0, 0.9, 2.6])
    nav_prev.button(
        "← Previous",
        disabled=cur_idx <= 0,
        use_container_width=True,
        key="ver_prev_btn",
        on_click=_step,
        args=(-1,),
    )
    nav_pos.markdown(
        f"<div class='civic-mono' style='text-align:center;padding-top:0.45rem;font-size:0.85rem;font-weight:600;'>"
        f"Incident {cur_idx + 1} of {len(event_ids)}</div>",
        unsafe_allow_html=True,
    )
    nav_next.button(
        "Next →",
        disabled=cur_idx >= len(event_ids) - 1,
        use_container_width=True,
        key="ver_next_btn",
        on_click=_step,
        args=(1,),
    )
    nav_jump.selectbox(
        "Jump to Incident",
        event_ids,
        format_func=lambda eid: labels_by_id.get(eid, str(eid)),
        label_visibility="collapsed",
        key="ver_jump_select",
        on_change=_on_jump,
    )

    event_id = cur_id
    with get_session(engine) as s:
        detail = get_violation_detail(s, event_id)
    if detail is None:
        st.warning(f"Incident `{event_id}` no longer exists.")
        return
    viol = detail["violation"]
    ev = detail["evidence"] or {}

    left, right = st.columns([1.5, 1])
    with left:
        show_raw = st.toggle(
            "Inspect Raw Unblurred Frame",
            value=False,
            key=f"ver_show_raw_{event_id}",
        )
        img_to_show = (
            ev.get("raw_image_path")
            if show_raw and ev.get("raw_image_path") and Path(ev["raw_image_path"]).is_file()
            else ev.get("image_path")
        )
        if img_to_show and Path(img_to_show).is_file():
            st.image(
                img_to_show,
                caption=f"{'Raw Original' if show_raw else 'Annotated Evidence'} — {event_id}",
                use_container_width=True,
            )

        st.markdown(
            f"**Detected Plate:** {plate_chip_html(viol['registration_number'])}",
            unsafe_allow_html=True,
        )
        if ev.get("number_plate_crop") and Path(ev["number_plate_crop"]).is_file():
            st.image(ev["number_plate_crop"], width=280)

    with right:
        with st.form(key=f"verify_form_{event_id}"):
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;'>"
                f"<span class='civic-mono' style='font-weight:600;'>{html.escape(event_id)} · {html.escape(viol['violation_type'])}</span>"
                f"{status_badge_html(viol['verification_status'])}</div>",
                unsafe_allow_html=True,
            )
            decision = st.radio(
                "Reviewer Decision",
                ["Approved", "Rejected", "Plate Unreadable"],
                index=0,
            )
            corrected_plate = st.text_input(
                "Manual Plate Correction (optional)",
                value=(
                    ""
                    if viol["registration_number"] == "Not Recognized"
                    else viol["registration_number"]
                ),
                placeholder="e.g. MH10AB1234",
            )
            reviewer_name = st.text_input(
                "Reviewer Name",
                value="Operator",
                placeholder="e.g. Inspector Meera",
            )
            notes = st.text_area(
                "Reviewer Notes",
                placeholder="Document visibility, rider count, or reason for approval/rejection...",
            )
            submitted = st.form_submit_button(
                "Submit Verification Decision", type="primary", use_container_width=True
            )
            if submitted:
                plate_arg = None if decision == "Plate Unreadable" else (corrected_plate or None)
                with get_session(engine) as s:
                    submit_verification(
                        s,
                        event_id,
                        decision,
                        reviewer_notes=notes,
                        corrected_plate=plate_arg,
                        reviewer_name=reviewer_name,
                    )
                clear_zip_cache_fn()
                st.session_state["ver_flash_msg"] = f"Saved `{decision}` decision for {event_id}."
                st.rerun()

        st.markdown("**Audit Trail**")
        if detail["verifications"]:
            st.dataframe(
                pd.DataFrame(detail["verifications"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No verification decisions logged for this incident yet.")

        with st.expander("Delete This Incident", expanded=False):
            v_del_confirm = st.checkbox(
                f"Confirm delete {event_id}",
                key=f"ver_del_confirm_{event_id}",
            )
            if st.button(
                "Delete Incident",
                disabled=not v_del_confirm,
                key=f"ver_del_btn_{event_id}",
            ):
                with get_session(engine) as s:
                    delete_violation(s, event_id, allowed_root=DATA_DIR)
                clear_zip_cache_fn()
                st.success(f"Deleted {event_id}.")
                st.rerun()


_CUSTOM_DETECTOR_METRICS = {
    "model": "custom_violation_yolo26s.pt",
    "split": "data/custom_dataset/test (233 images, 862 boxes)",
    "map50": 0.7764,
    "map50_95": 0.4218,
    "precision": 0.808,
    "recall": 0.831,
    "per_class": [
        {"Class": "helmet", "Precision": 0.8158, "Recall": 0.8239, "F1": 0.8198, "mAP@50": 0.7625},
        {"Class": "no_helmet", "Precision": 0.7266, "Recall": 0.7209, "F1": 0.7237, "mAP@50": 0.6401},
        {"Class": "license_plate", "Precision": 0.8716, "Recall": 0.8899, "F1": 0.8807, "mAP@50": 0.8550},
        {"Class": "motorcyclist", "Precision": 0.8186, "Recall": 0.8878, "F1": 0.8518, "mAP@50": 0.8480},
    ],
}

_CUSTOM_OCR_METRICS = {
    "model": "custom_indian_plate_ocr.onnx",
    "samples": 1643,
    "exact_match": 0.3110,
    "real_exact_match": 0.4266,
    "real_samples": 143,
    "cer": 0.1498,
    "latency_ms": 4.83,
}


def run_auto_retention_purge_once(
    engine: Any,
    session_state: dict[str, Any],
    retention_days: int = RETENTION_DAYS,
    clear_zip_cache_fn: Callable[[], None] | None = None,
) -> int | None:
    """Purge expired evidence once per session on startup and record the count."""
    if "auto_retention_last_purged" in session_state:
        return None
    with get_session(engine) as s:
        removed = purge_old_evidence(s, retention_days=int(retention_days))
    session_state["auto_retention_last_purged"] = int(removed)
    session_state["auto_retention_days"] = int(retention_days)
    if removed > 0 and clear_zip_cache_fn is not None:
        clear_zip_cache_fn()
    return int(removed)


def render_evaluation_tab(
    engine: Any,
    build_report_fn: Callable[[dict, dict, dict | None], str],
    clear_staged_uploads_fn: Callable[..., int],
    safe_delete_file_fn: Callable[[str | Path, Path], bool],
    clear_zip_cache_fn: Callable[[], None],
    is_job_running: bool = False,
    videos_dir: Path | None = None,
) -> None:
    """Render Evaluation metrics, custom model benchmarks, run history, and advanced maintenance."""
    vdir = videos_dir or VIDEOS_DIR
    run_auto_retention_purge_once(engine, st.session_state, RETENTION_DAYS, clear_zip_cache_fn)
    last_purged = int(st.session_state.get("auto_retention_last_purged", 0))
    active_days = int(st.session_state.get("auto_retention_days", RETENTION_DAYS))

    section_header("Operational Evaluation & Benchmark Proof", kicker="METRICS")
    st.caption(
        f"Auto-Retention: Active ({active_days} days) · Last startup purge: {last_purged} expired record(s) removed"
    )
    with get_session(engine) as s:
        metrics = get_evaluation_metrics(s)
        stats = get_dashboard_stats(s)
        runs = list_processing_runs(s)

    c1, c2, c3, c4, c5 = st.columns(5)
    prec_val = (
        f"{metrics['verified_precision']:.1%}"
        if metrics["verified_precision"] is not None
        else "N/A"
    )
    c1.markdown(
        kpi_card(
            "Verified Prec.",
            prec_val,
            f"{metrics['approved']} ok / {metrics['rejected']} rej",
            tone="forest" if metrics["verified_precision"] is not None else "neutral",
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        kpi_card("Plate OCR Rate", f"{metrics['plate_recognition_rate']:.1%}", tone="cobalt"),
        unsafe_allow_html=True,
    )
    c3.markdown(
        kpi_card("Unreadable", f"{metrics['unreadable_rate']:.1%}"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi_card("Avg FPS", f"{metrics['avg_processing_fps']:.2f}"),
        unsafe_allow_html=True,
    )
    c5.markdown(
        kpi_card("OCR Latency", f"{metrics['avg_ocr_latency_ms']:.0f} ms"),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 0.75rem'></div>", unsafe_allow_html=True)

    b_col, r_col = st.columns([1.4, 1])
    with b_col:
        section_header(
            "Custom 4-Class YOLO26s Detector Benchmark",
            kicker=_CUSTOM_DETECTOR_METRICS["model"],
        )
        st.caption(f"Holdout Split: `{_CUSTOM_DETECTOR_METRICS['split']}` · CPU (`imgsz=960`, `conf=0.35`, `iou=0.45`)")
        dm1, dm2, dm3, dm4 = st.columns(4)
        dm1.markdown(
            kpi_card("mAP@50", f"{_CUSTOM_DETECTOR_METRICS['map50']:.4f}", tone="forest"),
            unsafe_allow_html=True,
        )
        dm2.markdown(
            kpi_card("mAP@50-95", f"{_CUSTOM_DETECTOR_METRICS['map50_95']:.4f}", tone="cobalt"),
            unsafe_allow_html=True,
        )
        dm3.markdown(
            kpi_card("Precision", f"{_CUSTOM_DETECTOR_METRICS['precision']:.3f}"),
            unsafe_allow_html=True,
        )
        dm4.markdown(
            kpi_card("Recall", f"{_CUSTOM_DETECTOR_METRICS['recall']:.3f}"),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(_CUSTOM_DETECTOR_METRICS["per_class"]),
            use_container_width=True,
            hide_index=True,
        )

        bench = st.session_state.get("bench_result")
        if bench:
            st.markdown("**Live Ground-Truth Run Results**")
            bm1, bm2, bm3, bm4 = st.columns(4)
            bm1.markdown(kpi_card("Images", str(bench["images_evaluated"])), unsafe_allow_html=True)
            bm2.markdown(
                kpi_card("Precision", f"{bench['precision']:.3f}", tone="cobalt"),
                unsafe_allow_html=True,
            )
            bm3.markdown(
                kpi_card("Recall", f"{bench['recall']:.3f}", tone="cobalt"),
                unsafe_allow_html=True,
            )
            bm4.markdown(
                kpi_card("F1-Score", f"{bench['f1']:.3f}", tone="forest"),
                unsafe_allow_html=True,
            )
            st.dataframe(
                pd.DataFrame.from_dict(bench["per_class"], orient="index").reset_index(
                    names="Class"
                ),
                use_container_width=True,
                hide_index=True,
            )

        md_report = build_report_fn(metrics, stats, bench)
        st.download_button(
            "Export Evaluation Report (.md)",
            data=md_report.encode("utf-8"),
            file_name="evaluation_report.md",
            mime="text/markdown",
        )

    with r_col:
        section_header(
            "Custom ONNX Plate OCR Benchmark",
            kicker=_CUSTOM_OCR_METRICS["model"],
        )
        st.caption(
            f"Holdout Split: `data/indian_plates_ocr/test_annotations.csv` ({_CUSTOM_OCR_METRICS['samples']} plates)"
        )
        om1, om2 = st.columns(2)
        om1.markdown(
            kpi_card(
                "Real-Crop Exact",
                f"{_CUSTOM_OCR_METRICS['real_exact_match']:.2%}",
                f"61 / {_CUSTOM_OCR_METRICS['real_samples']} real plates",
                tone="forest",
            ),
            unsafe_allow_html=True,
        )
        om2.markdown(
            kpi_card(
                "All-Test Exact",
                f"{_CUSTOM_OCR_METRICS['exact_match']:.2%}",
                f"CER {_CUSTOM_OCR_METRICS['cer']:.4f} · {_CUSTOM_OCR_METRICS['latency_ms']:.2f} ms/plate",
                tone="cobalt",
            ),
            unsafe_allow_html=True,
        )
        audit_path = DATA_DIR / "custom_dataset" / "audit_report.json"
        if audit_path.is_file():
            try:
                audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
                st.caption(
                    f"Custom Dataset: {audit_data.get('total_images', 0)} images "
                    f"(balance ratio {audit_data.get('class_balance_ratio', 'N/A')}:1)"
                )
            except Exception:
                pass

    section_header("Video Processing Run History", kicker="RUN LOG")
    if runs:
        run_rows = [
            {
                "Run ID": r["run_id"],
                "Video": r["video_name"],
                "Camera": r["camera_id"],
                "Status": r["status"],
                "Frames": f"{r['processed_frames']} / {r['total_frames']}",
                "FPS": r["processing_fps"],
                "Vehicles": r["total_vehicles"],
                "Motorcycles": r["total_motorcycles"],
                "Violations": r["total_violations"],
                "Plates": r["plates_recognized"],
                "Avg OCR (ms)": r["avg_ocr_latency_ms"],
                "Started": r["started_at"],
            }
            for r in runs
        ]
        st.dataframe(pd.DataFrame(run_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No video processing runs recorded yet.")

    with st.expander("Advanced Maintenance", expanded=False):
        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown("**Live Ground-Truth Benchmark (`data/custom_dataset`)**")
            bench_split = st.selectbox(
                "Evaluation Split",
                ["test", "valid", "train"],
                format_func=lambda s: {
                    "test": "Custom Holdout Test Split",
                    "valid": "Custom Validation Split",
                    "train": "Custom Train Split",
                }[s],
                key="eval_bench_split",
            )
            custom_split_dir = DATA_DIR / "custom_dataset" / bench_split
            bench_dir = custom_split_dir if custom_split_dir.is_dir() else BENCHMARK_TEST_DIR
            if st.button("Run Ground-Truth F1 Benchmark", key="eval_run_bench_btn"):
                with st.spinner(
                    f"Evaluating custom YOLO26s detector across `{bench_split}` split..."
                ):
                    try:
                        st.session_state["bench_result"] = run_dataset_benchmark(bench_dir)
                    except FileNotFoundError as exc:
                        st.warning(f"Benchmark dataset unavailable: {exc}")

            st.markdown("**Evidence Retention & Privacy Cleanup**")
            days = st.number_input(
                "Retention Period (Days)",
                min_value=1,
                max_value=3650,
                value=int(RETENTION_DAYS),
            )
            if st.button("Purge Expired Evidence"):
                with get_session(engine) as s:
                    removed = purge_old_evidence(s, retention_days=int(days))
                st.session_state["auto_retention_last_purged"] = int(removed)
                clear_zip_cache_fn()
                st.success(
                    f"Purged {removed} violation record(s) older than {int(days)} day(s)."
                )
        with m_right:
            st.markdown("**Full Database & Generated Media Reset**")
            confirm_reset = st.checkbox(
                "Confirm delete all violations, runs, vehicles, and generated media (keeps models & datasets)",
                key="eval_reset_confirm",
            )
            if st.button(
                "Reset Database & Generated Files",
                disabled=not confirm_reset or is_job_running,
                key="eval_reset_btn",
            ):
                with get_session(engine) as s:
                    res_counts = reset_all_records(s, allowed_root=DATA_DIR)
                for tmp_file in list(vdir.glob("snapshot_*.jpg")) + list(
                    vdir.glob("annotated_run_*.mp4")
                ):
                    safe_delete_file_fn(tmp_file, vdir)
                clear_staged_uploads_fn(reset_all_uploaders=True)
                clear_zip_cache_fn()
                st.success(
                    f"Reset complete: removed {res_counts['violations']} violation(s), "
                    f"{res_counts['runs']} run(s), {res_counts['vehicles']} vehicle(s)."
                )
                st.rerun()
