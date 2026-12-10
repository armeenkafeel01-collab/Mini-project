"""
UI-02: Fleet Health Overview, Risk Ranking, Threshold Alerts & CSV Export.
"""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.data_loader import load_equipment_master, load_prediction_logs, load_sensor_readings
from src.statistics import summarize_fleet_health
from src.ui import (
    THEME_COLORS,
    apply_plotly_theme,
    init_shared_sidebar_filters,
    render_kpi_cards,
    render_tailwind_header,
)

st.set_page_config(page_title="Fleet Health Overview", page_icon="📊", layout="wide")

render_tailwind_header(
    title="Fleet Health Overview & Risk Triage",
    subtitle="Prioritize 24–48h failure interventions across shop zones and equipment categories (OQ-01, OQ-02).",
    badge="UI-02 • Fleet Risk Triage",
)

filters = init_shared_sidebar_filters()
eq_df = load_equipment_master()
pred_df = load_prediction_logs()
sensor_df = load_sensor_readings()

if not filters["zones"] or not filters["machine_types"]:
    st.info("No shop zones or equipment categories selected. Choose at least one filter option in the sidebar.")
    st.stop()

filtered_eq = eq_df[
    eq_df["shop_zone"].isin(filters["zones"])
    & eq_df["machine_type"].isin(filters["machine_types"])
].copy()

if filtered_eq.empty:
    st.info("No equipment units match the current filter combination.")
    st.stop()

latest_pred = (
    pred_df.sort_values("eval_timestamp")
    .groupby("machine_id", as_index=False)
    .tail(1)
)
latest_sensor = (
    sensor_df.sort_values("reading_timestamp")
    .groupby("machine_id", as_index=False)
    .tail(1)[["machine_id", "reading_timestamp", "temperature_c", "vibration_mms", "load_pct"]]
)

fleet = (
    filtered_eq.merge(latest_pred, on="machine_id", how="left")
    .merge(latest_sensor, on="machine_id", how="left")
    .sort_values("predicted_prob", ascending=False)
    .reset_index(drop=True)
)
fleet["predicted_prob"] = fleet["predicted_prob"].fillna(0.0)
fleet["risk_tier"] = fleet["risk_tier"].fillna("Low")
fleet["primary_driver"] = fleet["primary_driver"].fillna("Normal")

summary = summarize_fleet_health(fleet, threshold=filters["alert_threshold"])

render_kpi_cards([
    {"label": "Healthy (Low Risk)", "value": str(summary["low_risk_count"]), "delta": "Prob < 30%", "tone": "healthy"},
    {"label": "Warning (Medium)", "value": str(summary["medium_risk_count"]), "delta": "30% – 69%", "tone": "warning"},
    {"label": "Critical (High Risk)", "value": str(summary["high_risk_count"]), "delta": "Prob >= 70%", "tone": "critical"},
    {
        "label": f"Alerts (>= {int(filters['alert_threshold'] * 100)}%)",
        "value": str(summary["alert_count"]),
        "delta": "Actionable Triage",
        "tone": "critical" if summary["alert_count"] > 0 else "navy",
    },
])

col1, col2 = st.columns(2)

with col1:
    bar_df = fleet.sort_values("predicted_prob", ascending=True).copy()
    bar_df["prob_pct"] = (bar_df["predicted_prob"] * 100).round(1)
    fig_rank = px.bar(
        bar_df,
        x="prob_pct",
        y="machine_name",
        color="risk_tier",
        orientation="h",
        color_discrete_map={
            "Low": THEME_COLORS["emerald"],
            "Medium": THEME_COLORS["amber"],
            "High": THEME_COLORS["red"],
        },
        labels={"prob_pct": "Predicted 24h Failure Risk (%)", "machine_name": "Equipment Unit", "risk_tier": "Tier"},
    )
    fig_rank.add_vline(
        x=filters["alert_threshold"] * 100.0,
        line_dash="dash",
        line_color=THEME_COLORS["red"],
        annotation_text="Alert Cutoff",
    )
    apply_plotly_theme(fig_rank, title="Ranked Failure Probability by Machine (OQ-01)", height=420)
    st.plotly_chart(fig_rank, use_container_width=True)

with col2:
    type_counts = (
        fleet.groupby(["machine_type", "risk_tier"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    fig_cat = px.bar(
        type_counts,
        x="machine_type",
        y="count",
        color="risk_tier",
        barmode="stack",
        color_discrete_map={
            "Low": THEME_COLORS["emerald"],
            "Medium": THEME_COLORS["amber"],
            "High": THEME_COLORS["red"],
        },
        category_orders={"risk_tier": ["Low", "Medium", "High"]},
        labels={"machine_type": "Equipment Category", "count": "Machines", "risk_tier": "Tier"},
    )
    apply_plotly_theme(fig_cat, title="Fleet Health Breakdown by Category (OQ-02)", height=420)
    st.plotly_chart(fig_cat, use_container_width=True)

st.subheader("Active High-Risk Alerts & Fleet Triage Table")
alerts_only = st.checkbox("Show only machines above alert threshold", value=False)
display_df = fleet[fleet["predicted_prob"] >= filters["alert_threshold"]] if alerts_only else fleet

cols_to_show = [
    "machine_id", "machine_name", "machine_type", "shop_zone",
    "temperature_c", "vibration_mms", "load_pct",
    "predicted_prob", "risk_tier", "primary_driver", "reading_timestamp",
]
st.dataframe(display_df[cols_to_show], use_container_width=True, hide_index=True)

st.download_button(
    label="Download Filtered Risk Summary CSV",
    data=display_df[cols_to_show].to_csv(index=False).encode("utf-8"),
    file_name="fleet_risk_summary.csv",
    mime="text/csv",
)
