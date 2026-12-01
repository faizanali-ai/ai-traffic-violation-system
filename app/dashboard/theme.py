"""Civic Forensic Dispatch visual design tokens, CSS, badges, plate chips, and Plotly styling."""

import html
import re
from typing import Any

import streamlit as st

CIVIC_TOKENS = {
    "bg_canvas": "#F4F3EF",
    "bg_surface": "#FFFFFF",
    "bg_recessed": "#EAE7DF",
    "border_hairline": "#DCD9D0",
    "border_strong": "#C4BFB3",
    "ink_primary": "#141619",
    "ink_secondary": "#525866",
    "ink_muted": "#737986",
    "vermilion": "#D92D20",
    "amber": "#B45309",
    "forest": "#067647",
    "cobalt": "#175CD3",
    "slate": "#475467",
}

_TONE_ACCENT = {
    "vermilion": "#D92D20",
    "amber": "#B45309",
    "forest": "#067647",
    "cobalt": "#175CD3",
    "neutral": "#DCD9D0",
}

_CIVIC_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

  html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #F4F3EF;
    color: #141619;
  }

  .block-container {
    padding-top: 2.2rem;
    padding-bottom: 2.5rem;
    max-width: 1420px;
  }

  h1, h2, h3, h4 {
    font-family: 'IBM Plex Sans', sans-serif;
    letter-spacing: -0.02em;
    font-weight: 600;
    color: #141619;
  }

  code, pre, .civic-mono {
    font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace !important;
    font-variant-numeric: tabular-nums;
  }

  /* Command Header */
  .civic-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    background: #FFFFFF;
    border: 1px solid #DCD9D0;
    border-top: 3px solid #141619;
    border-radius: 3px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.65rem;
  }
  .civic-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #525866;
    margin: 0 0 0.15rem 0;
  }
  .civic-title {
    font-size: 1.38rem;
    font-weight: 700;
    color: #141619;
    margin: 0;
    line-height: 1.2;
  }
  .civic-subtitle {
    font-size: 0.84rem;
    color: #525866;
    margin: 0.18rem 0 0 0;
  }
  .civic-header-pills {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
  }

  /* Top Segmented Navigation Strip */
  div[data-testid="stHorizontalBlock"]:has(div[class*="st-key-nav_btn_"]) {
    background: #EAE7DF;
    border: 1px solid #DCD9D0;
    border-radius: 3px;
    padding: 0.3rem 0.4rem;
    margin-bottom: 0.95rem;
    gap: 0.35rem;
  }
  div[class*="st-key-nav_btn_"] button {
    border-radius: 3px !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    padding: 0.38rem 0.5rem !important;
    min-height: 2.2rem !important;
    white-space: nowrap !important;
  }
  div[class*="st-key-nav_btn_"] button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #525866 !important;
    border: 1px solid #DCD9D0 !important;
  }
  div[class*="st-key-nav_btn_"] button[kind="secondary"]:hover {
    color: #141619 !important;
    border-color: #141619 !important;
  }
  div[class*="st-key-nav_btn_"] button[kind="primary"] {
    background: #141619 !important;
    color: #FFFFFF !important;
    border: 1px solid #141619 !important;
  }

  /* Ledger KPI Cells */
  .civic-kpi {
    background: #FFFFFF;
    border: 1px solid #DCD9D0;
    border-radius: 3px;
    padding: 0.75rem 0.9rem;
    min-height: 102px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .civic-kpi-label {
    font-size: 0.69rem;
    font-weight: 600;
    color: #525866;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    white-space: normal;
    line-height: 1.25;
  }
  .civic-kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.62rem;
    font-weight: 600;
    color: #141619;
    font-variant-numeric: tabular-nums;
    margin-top: 0.25rem;
    line-height: 1.15;
  }
  .civic-kpi-sub {
    font-size: 0.75rem;
    color: #737986;
    margin-top: 0.2rem;
    font-variant-numeric: tabular-nums;
  }

  /* Square-edged Status Badges */
  .cr-badge {
    display: inline-block;
    padding: 0.18rem 0.55rem;
    border-radius: 3px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    font-variant-numeric: tabular-nums;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .badge-pending {
    background: rgba(180, 83, 9, 0.09);
    color: #B45309;
    border-color: rgba(180, 83, 9, 0.28);
  }
  .badge-approved {
    background: rgba(6, 118, 71, 0.08);
    color: #067647;
    border-color: rgba(6, 118, 71, 0.28);
  }
  .badge-rejected {
    background: rgba(217, 45, 32, 0.08);
    color: #D92D20;
    border-color: rgba(217, 45, 32, 0.28);
  }
  .badge-unreadable {
    background: #EAE7DF;
    color: #475467;
    border-color: #C4BFB3;
  }
  .badge-repeat {
    background: rgba(217, 45, 32, 0.10);
    color: #D92D20;
    border-color: rgba(217, 45, 32, 0.35);
  }
  .badge-live {
    background: rgba(23, 92, 211, 0.09);
    color: #175CD3;
    border-color: rgba(23, 92, 211, 0.32);
  }

  /* HSRP-inspired License Plate Chip */
  .civic-plate-wrap {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    flex-wrap: wrap;
  }
  .civic-plate {
    display: inline-flex;
    align-items: center;
    background: #FFFFFF;
    color: #141619;
    border: 1.5px solid #141619;
    border-left: 5px solid #175CD3;
    border-radius: 3px;
    padding: 0.14rem 0.55rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.84rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    font-variant-numeric: tabular-nums;
  }
  .civic-plate-unreadable {
    display: inline-flex;
    align-items: center;
    background: #EAE7DF;
    color: #525866;
    border: 1px dashed #737986;
    border-radius: 3px;
    padding: 0.14rem 0.55rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    font-weight: 500;
  }

  /* Section Headers & Banners */
  .civic-section-hdr {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid #DCD9D0;
    padding-bottom: 0.4rem;
    margin: 0.85rem 0 0.75rem 0;
  }
  .civic-section-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: #141619;
    margin: 0;
  }
  .civic-section-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #737986;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-right: 0.5rem;
  }
  .civic-banner-alert {
    background: rgba(217, 45, 32, 0.07);
    border: 1px solid rgba(217, 45, 32, 0.30);
    border-left: 4px solid #D92D20;
    border-radius: 3px;
    padding: 0.65rem 0.9rem;
    color: #141619;
    font-size: 0.90rem;
    font-weight: 600;
    margin: 0.5rem 0 0.85rem 0;
  }
  .civic-banner-ok {
    background: rgba(6, 118, 71, 0.07);
    border: 1px solid rgba(6, 118, 71, 0.28);
    border-left: 4px solid #067647;
    border-radius: 3px;
    padding: 0.65rem 0.9rem;
    color: #141619;
    font-size: 0.90rem;
    font-weight: 600;
    margin: 0.5rem 0 0.85rem 0;
  }
  .civic-mandate {
    background: #FFFFFF;
    border: 1px solid #DCD9D0;
    border-left: 4px solid #175CD3;
    border-radius: 3px;
    padding: 0.65rem 0.95rem;
    font-size: 0.85rem;
    color: #141619;
    margin-bottom: 0.9rem;
  }
  .civic-case-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
    background: #FFFFFF;
    border: 1px solid #DCD9D0;
    border-radius: 3px;
    padding: 0.7rem 0.95rem;
    margin: 0.5rem 0 0.85rem 0;
  }
</style>
"""


def inject_civic_theme() -> None:
    """Inject the Civic Forensic Dispatch CSS tokens into the active Streamlit page."""
    st.markdown(_CIVIC_CSS, unsafe_allow_html=True)


def status_badge_html(status: str) -> str:
    """Render a compact, XSS-safe semantic badge for workflow or system status."""
    norm = str(status).strip()
    cls_map = {
        "Pending Review": "badge-pending",
        "RUNNING": "badge-pending",
        "LIVE JOB": "badge-live",
        "Approved": "badge-approved",
        "COMPLETED": "badge-approved",
        "SYSTEM READY": "badge-approved",
        "Rejected": "badge-rejected",
        "FAILED": "badge-rejected",
        "Plate Unreadable": "badge-unreadable",
        "CANCELLED": "badge-unreadable",
    }
    cls = cls_map.get(norm, "badge-unreadable")
    return f'<span class="cr-badge {cls}">{html.escape(norm)}</span>'


def kpi_card(label: str, value: str, sub: str = "", tone: str = "neutral") -> str:
    """Render a flat forensic ledger KPI cell with tabular monospace numerals."""
    accent = _TONE_ACCENT.get(tone, _TONE_ACCENT["neutral"])
    border_style = (
        f"border-left: 3px solid {accent};" if tone != "neutral" else ""
    )
    sub_html = (
        f'<div class="civic-kpi-sub">{html.escape(str(sub))}</div>'
        if sub
        else '<div class="civic-kpi-sub">&nbsp;</div>'
    )
    return (
        f'<div class="civic-kpi" style="{border_style}">'
        f'<div class="civic-kpi-label">{html.escape(str(label))}</div>'
        f'<div class="civic-kpi-value">{html.escape(str(value))}</div>'
        f"{sub_html}</div>"
    )


def plate_chip_html(plate_text: str, repeat_count: int = 0) -> str:
    """Render an HSRP-inspired monospace plate badge (or muted dashed chip if unreadable)."""
    raw = str(plate_text or "").strip()
    if not raw or raw == "Not Recognized":
        chip = '<span class="civic-plate-unreadable">NOT RECOGNIZED</span>'
    else:
        cleaned = re.sub(r"[^A-Za-z0-9 -]", "", raw).upper()
        chip = f'<span class="civic-plate">{html.escape(cleaned)}</span>'

    repeat_html = (
        f'<span class="cr-badge badge-repeat">REPEAT {int(repeat_count)}x</span>'
        if int(repeat_count) >= 2
        else ""
    )
    return f'<span class="civic-plate-wrap">{chip}{repeat_html}</span>'


def section_header(title: str, kicker: str = "", right_html: str = "") -> None:
    """Render a crisp Swiss hairline section header."""
    kicker_html = (
        f'<span class="civic-section-kicker">{html.escape(kicker)}</span>'
        if kicker
        else ""
    )
    st.markdown(
        f'<div class="civic-section-hdr">'
        f'<div>{kicker_html}<span class="civic-section-title">{html.escape(title)}</span></div>'
        f"<div>{right_html}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: Any, height: int = 290) -> Any:
    """Apply unified warm-civic light typography and hairline gridlines to a Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="IBM Plex Sans, -apple-system, sans-serif",
            color="#141619",
            size=12,
        ),
        title_font=dict(
            family="IBM Plex Sans, sans-serif",
            size=14,
            color="#141619",
        ),
        margin=dict(l=14, r=18, t=42, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11, color="#525866"),
        ),
    )
    fig.update_xaxes(
        gridcolor="#E5E2DA",
        linecolor="#DCD9D0",
        tickfont=dict(color="#525866", size=11),
        title_font=dict(color="#525866", size=11),
    )
    fig.update_yaxes(
        gridcolor="#E5E2DA",
        linecolor="#DCD9D0",
        tickfont=dict(color="#525866", size=11),
        title_font=dict(color="#525866", size=11),
    )
    return fig
