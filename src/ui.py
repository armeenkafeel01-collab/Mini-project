"""
Reusable UI framework helpers for the Predictive Maintenance & Failure Forecasting System.

Provides Tailwind-styled hero headers, responsive KPI cards, and insight callouts
rendered via `st.iframe` (with graceful `st.components.v1.html` fallback), plus shared
`st.session_state` sidebar filters and standardized Plotly styling.
"""

from __future__ import annotations

import html
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

import streamlit as st

if TYPE_CHECKING:
    import plotly.graph_objects as go

TAILWIND_CDN = "https://cdn.tailwindcss.com"

THEME_COLORS: Dict[str, str] = {
    "navy": "#1B365D",
    "emerald": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate_bg": "#F8FAFC",
}

TONE_STYLES: Dict[str, Dict[str, str]] = {
    "navy": {"border": "border-l-blue-900", "badge": "bg-blue-50 text-blue-900", "accent": "#1B365D"},
    "healthy": {"border": "border-l-emerald-600", "badge": "bg-emerald-50 text-emerald-700", "accent": "#059669"},
    "warning": {"border": "border-l-amber-500", "badge": "bg-amber-50 text-amber-700", "accent": "#D97706"},
    "critical": {"border": "border-l-red-600", "badge": "bg-red-50 text-red-700", "accent": "#DC2626"},
}


def _render_iframe(html_doc: str, height: int) -> None:
    """Render sanitized HTML in an isolated iframe using `st.iframe` when available."""
    if hasattr(st, "iframe"):
        st.iframe(html_doc, height=height)
    else:
        st.components.v1.html(html_doc, height=height, scrolling=False)


def _wrap_tailwind_html(body_html: str) -> str:
    """Wrap body markup in a lightweight Tailwind CDN + offline-safe fallback shell."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <script src="{TAILWIND_CDN}"></script>
  <style>
    * {{ box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    body {{ margin: 0; padding: 2px 4px; background: transparent; color: #1F2937; }}
    .fallback-hero {{ background: linear-gradient(135deg, #1B365D 0%, #2B6CB0 100%); color: #FFFFFF; border-radius: 12px; padding: 18px 22px; }}
    .fallback-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
    .fallback-card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.06); }}
  </style>
</head>
<body>
{body_html}
</body>
</html>"""


def render_tailwind_header(
    title: str,
    subtitle: str,
    badge: str = "Predictive Maintenance & Failure Forecasting",
    height: int = 122,
) -> None:
    """Render a responsive Tailwind hero banner via `st.iframe`."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    safe_badge = html.escape(badge)

    body = f"""
    <div class="fallback-hero bg-gradient-to-r from-[#1B365D] to-[#2B6CB0] text-white rounded-xl px-6 py-4 shadow-md border border-slate-700/20">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-white/15 text-blue-100 tracking-wide uppercase">
          {safe_badge}
        </span>
        <span class="text-xs text-blue-100 font-medium">Synthetic Telemetry &bull; SQLite + ML</span>
      </div>
      <h1 class="mt-2 text-xl sm:text-2xl font-bold tracking-tight text-white">{safe_title}</h1>
      <p class="mt-1 text-xs sm:text-sm text-blue-100">{safe_sub}</p>
    </div>
    """
    _render_iframe(_wrap_tailwind_html(body), height=height)


def render_kpi_cards(cards: Sequence[Dict[str, Any]], height: int = 132) -> None:
    """
    Render a responsive row of 1-4 Tailwind KPI cards via `st.iframe`.

    Each dict accepts: `label`, `value`, `delta` (optional), and `tone`
    ('navy' | 'healthy' | 'warning' | 'critical').
    """
    card_blocks: List[str] = []
    for item in cards:
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "-")))
        delta = html.escape(str(item.get("delta", "")))
        tone_key = str(item.get("tone", "navy"))
        tone = TONE_STYLES.get(tone_key, TONE_STYLES["navy"])

        delta_html = (
            f'<span class="inline-block mt-1.5 px-2 py-0.5 rounded-md text-xs font-semibold {tone["badge"]}">{delta}</span>'
            if delta
            else ""
        )
        card_blocks.append(
            f"""
            <div class="fallback-card bg-white rounded-xl border border-slate-200 border-l-4 {tone['border']} p-4 shadow-sm" style="border-left: 4px solid {tone['accent']};">
              <div class="text-xs font-semibold uppercase tracking-wider text-slate-500">{label}</div>
              <div class="mt-1 text-2xl font-bold text-slate-900">{value}</div>
              {delta_html}
            </div>
            """
        )

    body = f"""
    <div class="fallback-grid grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
      {''.join(card_blocks)}
    </div>
    """
    _render_iframe(_wrap_tailwind_html(body), height=height)


def render_insight_box(title: str, message: str, tone: str = "navy", height: int = 104) -> None:
    """Render a compact Tailwind callout card summarizing an analytical finding."""
    t_style = TONE_STYLES.get(tone, TONE_STYLES["navy"])
    safe_title = html.escape(title)
    safe_msg = html.escape(message)
    body = f"""
    <div class="bg-white rounded-xl border border-slate-200 border-l-4 {t_style['border']} px-4 py-3 shadow-sm" style="border-left: 4px solid {t_style['accent']};">
      <div class="text-xs font-bold uppercase tracking-wide text-slate-700">{safe_title}</div>
      <p class="mt-1 text-sm text-slate-700 leading-snug">{safe_msg}</p>
    </div>
    """
    _render_iframe(_wrap_tailwind_html(body), height=height)


def init_shared_sidebar_filters(
    zones: Optional[List[str]] = None,
    machine_types: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Initialize and render shared sidebar filters persisted in `st.session_state`."""
    all_zones = zones or ["Zone-A Machining", "Zone-B Utilities", "Zone-C Assembly"]
    all_types = machine_types or ["CNC Spindle", "Centrifugal Pump", "Air Compressor", "Conveyor Motor"]

    if "selected_zones" not in st.session_state:
        st.session_state["selected_zones"] = list(all_zones)
    if "selected_types" not in st.session_state:
        st.session_state["selected_types"] = list(all_types)
    if "alert_threshold" not in st.session_state:
        st.session_state["alert_threshold"] = 0.70

    with st.sidebar:
        st.markdown("### Fleet Filters")
        st.multiselect("Shop Zone", options=all_zones, key="selected_zones")
        st.multiselect("Equipment Category", options=all_types, key="selected_types")
        st.slider(
            "High-Risk Alert Cutoff",
            min_value=0.30,
            max_value=0.90,
            step=0.05,
            key="alert_threshold",
            help="Machines at or above this predicted failure probability trigger High-Risk alerts (RULE-01).",
        )
        st.caption("All telemetry is 100% synthetic (Seed 42).")

    return {
        "zones": st.session_state["selected_zones"],
        "machine_types": st.session_state["selected_types"],
        "alert_threshold": float(st.session_state["alert_threshold"]),
    }


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent corporate industrial Plotly styling across all screens."""
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "font": {"size": 15, "color": THEME_COLORS["navy"]}} if title else None,
        height=height,
        margin={"l": 45, "r": 25, "t": 48 if title else 24, "b": 42},
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#1F2937"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig
