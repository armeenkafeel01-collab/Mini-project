"""
UI-01: Home Overview KPIs & About — Predictive Maintenance and Failure Forecasting System.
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
    render_insight_box,
    render_kpi_cards,
    render_tailwind_header,
)

st.set_page_config(
    page_title="Predictive Maintenance & Failure Forecasting",
    page_icon="⚙️",
    layout="wide",
)

render_tailwind_header(
    title="Predictive Maintenance & Failure Forecasting System",
    subtitle="Early-warning equipment health analytics & 24–48h failure forecasting on synthetic temperature and vibration telemetry.",
    badge="UI-01 • Executive Overview",
)

filters = init_shared_sidebar_filters()
eq_df = load_equipment_master()
pred_df = load_prediction_logs()
sensor_df = load_sensor_readings()

if not filters["zones"] or not filters["machine_types"]:
    st.info("Select at least one Shop Zone and Equipment Category in the sidebar to view fleet KPIs.")
    st.stop()

filtered_eq = eq_df[
    eq_df["shop_zone"].isin(filters["zones"])
    & eq_df["machine_type"].isin(filters["machine_types"])
].copy()

latest_pred = (
    pred_df.sort_values("eval_timestamp")
    .groupby("machine_id", as_index=False)
    .tail(1)
)
fleet = filtered_eq.merge(latest_pred, on="machine_id", how="left")
fleet["predicted_prob"] = fleet["predicted_prob"].fillna(0.0)
fleet["risk_tier"] = fleet["risk_tier"].fillna("Low")

summary = summarize_fleet_health(fleet, threshold=filters["alert_threshold"])

render_kpi_cards([
    {
        "label": "Monitored Assets",
        "value": f"{summary['total_machines']} Units",
        "delta": f"{len(filters['zones'])} Active Zones",
        "tone": "navy",
    },
    {
        "label": "Critical / High Risk",
        "value": f"{summary['high_risk_count']} Assets",
        "delta": f"Cutoff >= {int(filters['alert_threshold'] * 100)}%: {summary['alert_count']} Alerts",
        "tone": "critical" if summary["alert_count"] > 0 else "healthy",
    },
    {
        "label": "Average Fleet Risk",
        "value": f"{summary['avg_risk_prob'] * 100:.1f}%",
        "delta": f"Warning: {summary['medium_risk_count']} | Healthy: {summary['low_risk_count']}",
        "tone": "warning" if summary["medium_risk_count"] > 0 else "healthy",
    },
    {
        "label": "Clean Telemetry Rows",
        "value": f"{len(sensor_df):,}",
        "delta": "100% Synthetic • 0 PII",
        "tone": "healthy",
    },
])

if not fleet.empty:
    top_machine = fleet.sort_values("predicted_prob", ascending=False).iloc[0]
    render_insight_box(
        title="Priority Maintenance Insight",
        message=(
            f"Highest immediate risk: {top_machine['machine_name']} ({top_machine['machine_id']}, "
            f"{top_machine['shop_zone']}) at {top_machine['predicted_prob'] * 100:.1f}% failure probability "
            f"[{top_machine['risk_tier']} Risk | Driver: {top_machine.get('primary_driver', 'Combined')}]."
        ),
        tone="critical" if top_machine["predicted_prob"] >= filters["alert_threshold"] else "navy",
    )

    zone_counts = (
        fleet.groupby(["shop_zone", "risk_tier"], as_index=False)
        .size()
        .rename(columns={"size": "machines"})
    )
    fig = px.bar(
        zone_counts,
        x="shop_zone",
        y="machines",
        color="risk_tier",
        barmode="stack",
        color_discrete_map={
            "Low": THEME_COLORS["emerald"],
            "Medium": THEME_COLORS["amber"],
            "High": THEME_COLORS["red"],
        },
        category_orders={"risk_tier": ["Low", "Medium", "High"]},
        labels={"shop_zone": "Shop Zone", "machines": "Equipment Count", "risk_tier": "Risk Tier"},
    )
    apply_plotly_theme(fig, title="Fleet Risk Distribution by Shop Zone (OQ-02)")
    st.plotly_chart(fig, use_container_width=True)

with st.expander("About This System, Operational Questions (OQ-01..OQ-10) & Synthetic Data"):
    st.markdown(
        """
        **Author:** Armeen Kafeel (Roll No: `2500320140032`, MCA 2nd Year Data Analytics, ABES Engineering College)  
        **Mentor:** Dinesh Sereno  

        **Pages Included:**
        1. **Fleet Health Overview (`UI-02`)** — 24–48h failure risk ranking, dynamic alert threshold slider, and CSV handover export (`OQ-01`, `OQ-02`).
        2. **Sensor EDA & Statistics (`UI-03`)** — Pre-failure temperature/vibration trajectories, healthy vs. failing descriptive stats, correlation heatmaps, and Welch *t*-test / Mann–Whitney *U* significance tests (`OQ-03`–`OQ-06`).
        3. **Failure Forecasting ML (`UI-04`)** — Logistic Regression vs. Random Forest holdout comparison, ROC curves, interactive confusion matrix, and feature importance (`OQ-05`, `OQ-08`).
        4. **What-If & Batch Scoring (`UI-05`)** — Interactive sensor risk simulator and `RULE-08` validated batch CSV scoring (`OQ-09`, `OQ-01`).
        5. **Maintenance & Data Audit (`UI-06`)** — Failure mode Pareto, pre/post-repair stability deltas, and raw-vs-clean data quality audit (`OQ-07`, `OQ-10`).
        """
    )
