"""
UI-05: Interactive What-If Risk Simulator & Validated Batch CSV Scoring.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_equipment_master, validate_batch_csv
from src.ml_model import CATEGORY_RATED_LIMITS, load_model_bundle, predict_single_scenario, score_batch_dataframe
from src.ui import (
    THEME_COLORS,
    apply_plotly_theme,
    init_shared_sidebar_filters,
    render_insight_box,
    render_tailwind_header,
)

st.set_page_config(page_title="What-If & Batch Scoring", page_icon="🧪", layout="wide")

render_tailwind_header(
    title="What-If Risk Simulator & Batch CSV Scoring",
    subtitle="Test hypothetical operating conditions before extending runs, or validate & score uploaded sensor CSV batches (OQ-09, BR-10, BR-13).",
    badge="UI-05 • Simulator & Batch Scoring",
)

init_shared_sidebar_filters()
bundle = load_model_bundle()
eq_df = load_equipment_master()

tab_sim, tab_batch = st.tabs(["What-If Risk Simulator", "Batch CSV Scoring & Download"])

with tab_sim:
    c1, c2, c3 = st.columns(3)
    with c1:
        m_type = st.selectbox("Equipment Category", options=list(CATEGORY_RATED_LIMITS.keys()))
        temp_in = st.slider("Temperature (°C)", min_value=20.0, max_value=135.0, value=78.0, step=0.5)
    with c2:
        vib_in = st.slider("RMS Vibration (mm/s)", min_value=0.2, max_value=18.0, value=3.8, step=0.1)
        load_in = st.slider("Operating Load (%)", min_value=10.0, max_value=100.0, value=82.0, step=1.0)
    with c3:
        rpm_in = st.number_input("Rotational Speed (RPM)", min_value=200, max_value=6000, value=3100, step=50)
        hours_in = st.number_input("Cumulative Operating Hours", min_value=0.0, max_value=25000.0, value=4800.0, step=100.0)

    res = predict_single_scenario(
        bundle,
        machine_type=m_type,
        temperature_c=temp_in,
        vibration_mms=vib_in,
        rpm=int(rpm_in),
        load_pct=float(load_in),
        operating_hours=float(hours_in),
    )

    g_col, i_col = st.columns([1.2, 1.0])
    with g_col:
        prob_pct = res["predicted_prob"] * 100.0
        gauge_color = (
            THEME_COLORS["red"] if res["risk_tier"] == "High"
            else (THEME_COLORS["amber"] if res["risk_tier"] == "Medium" else THEME_COLORS["emerald"])
        )
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                number={"suffix": "%", "font": {"size": 36}},
                title={"text": f"Predicted 24h Failure Risk ({res['risk_tier']})"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, 30], "color": "#ECFDF5"},
                        {"range": [30, 70], "color": "#FFFBEB"},
                        {"range": [70, 100], "color": "#FEF2F2"},
                    ],
                    "threshold": {"line": {"color": "#1B365D", "width": 4}, "thickness": 0.75, "value": 70},
                },
            )
        )
        apply_plotly_theme(fig_gauge, height=340)
        st.plotly_chart(fig_gauge, use_container_width=True)

    with i_col:
        tone = "critical" if res["risk_tier"] == "High" else ("warning" if res["risk_tier"] == "Medium" else "healthy")
        render_insight_box(
            title=f"Scenario Assessment — {res['risk_tier']} Risk Tier",
            message=(
                f"Estimated 24h failure probability: {prob_pct:.1f}% | Primary Driver: {res['primary_driver']} | "
                f"Thermal Utilization: {res['temp_utilization_pct']:.1f}% | Vibration Utilization: {res['vib_utilization_pct']:.1f}%."
            ),
            tone=tone,
            height=130,
        )
        st.markdown(
            """
            **Operational Guidance (`RULE-01`):**
            - **Low (< 30%):** Safe to continue scheduled run.
            - **Medium (30%–69%):** Increase monitoring cadence & schedule preventive inspection.
            - **High (>= 70%):** Immediate maintenance triage recommended before next shift.
            """
        )

with tab_batch:
    st.markdown("Upload a CSV containing columns: `machine_id`, `temperature_c`, `vibration_mms`, `rpm`, `load_pct`, `operating_hours`.")
    sample_template = pd.DataFrame([
        {"machine_id": "MCH-001", "reading_timestamp": "2026-12-10T08:00:00", "temperature_c": 58.2, "vibration_mms": 1.9, "rpm": 3150, "load_pct": 64.0, "operating_hours": 3200.0},
        {"machine_id": "MCH-002", "reading_timestamp": "2026-12-10T08:00:00", "temperature_c": 85.6, "vibration_mms": 5.3, "rpm": 3290, "load_pct": 91.0, "operating_hours": 5950.0},
    ])
    st.download_button(
        label="Download Sample Batch CSV Template",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="sample_sensor_batch.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Sensor Telemetry CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV file: {exc}")
            st.stop()

        is_valid, msg = validate_batch_csv(batch_df)
        if not is_valid:
            st.error(f"Validation failed (RULE-08): {msg}")
        else:
            st.success(msg)
            scored_batch = score_batch_dataframe(bundle, batch_df, eq_df=eq_df)
            st.dataframe(scored_batch, use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Scored Batch Results CSV",
                data=scored_batch.to_csv(index=False).encode("utf-8"),
                file_name="scored_batch_predictions.csv",
                mime="text/csv",
            )
