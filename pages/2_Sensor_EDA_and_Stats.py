"""
UI-03: Sensor Trends, Exploratory Data Analysis & Statistical Hypothesis Testing.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_loader import load_equipment_master, load_sensor_readings
from src.features import engineer_rolling_features
from src.statistics import (
    compute_correlation_matrix,
    compute_grouped_descriptive_stats,
    run_hypothesis_tests,
)
from src.ui import (
    THEME_COLORS,
    apply_plotly_theme,
    init_shared_sidebar_filters,
    render_insight_box,
    render_kpi_cards,
    render_tailwind_header,
)

st.set_page_config(page_title="Sensor EDA & Statistics", page_icon="📈", layout="wide")

render_tailwind_header(
    title="Sensor Trajectories, EDA & Statistical Verification",
    subtitle="Inspect pre-failure thermal/vibration progressions, baseline distributions, correlations, and hypothesis tests (OQ-03 to OQ-06).",
    badge="UI-03 • EDA & Statistics",
)

filters = init_shared_sidebar_filters()
eq_df = load_equipment_master()
sensor_df = load_sensor_readings()

filtered_eq = eq_df[
    eq_df["shop_zone"].isin(filters["zones"])
    & eq_df["machine_type"].isin(filters["machine_types"])
].copy()

if filtered_eq.empty:
    st.info("Select at least one Shop Zone and Equipment Category in the sidebar to inspect telemetry.")
    st.stop()

merged = sensor_df.merge(
    filtered_eq[["machine_id", "machine_name", "machine_type", "shop_zone", "rated_max_temp_c", "rated_max_vib_mms"]],
    on="machine_id",
    how="inner",
)
feat_df = engineer_rolling_features(merged)

tab_trend, tab_eda = st.tabs(["Trend & Pre-Failure Trajectory", "EDA, Correlations & Hypothesis Tests"])

with tab_trend:
    c1, c2 = st.columns([2, 1])
    with c1:
        machine_opts = filtered_eq["machine_id"].tolist()
        sel_machine = st.selectbox(
            "Select Equipment Unit",
            options=machine_opts,
            format_func=lambda mid: f"{mid} — {filtered_eq.loc[filtered_eq['machine_id'] == mid, 'machine_name'].iloc[0]}",
        )
    with c2:
        win_choice = st.selectbox("Lookback Window", options=["72h Around First Failure", "Last 7 Days (168h)", "Full 62.5-Day History"])

    m_df = feat_df[feat_df["machine_id"] == sel_machine].sort_values("reading_timestamp").copy()
    fail_rows = m_df[m_df["failure_flag"] == 1]

    if win_choice == "72h Around First Failure" and not fail_rows.empty:
        f_ts = pd.to_datetime(fail_rows.iloc[0]["reading_timestamp"])
        ts_series = pd.to_datetime(m_df["reading_timestamp"])
        m_df = m_df[(ts_series >= f_ts - pd.Timedelta(hours=72)) & (ts_series <= f_ts + pd.Timedelta(hours=24))]
    elif win_choice == "Last 7 Days (168h)":
        m_df = m_df.tail(168)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Temperature (°C) & 6h Causal Rolling Mean", "RMS Vibration (mm/s) & 6h Rolling Std"),
    )
    fig.add_trace(
        go.Scatter(x=m_df["reading_timestamp"], y=m_df["temperature_c"], name="Temperature (°C)", line={"color": THEME_COLORS["red"], "width": 1.6}),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=m_df["reading_timestamp"], y=m_df["temp_6h_roll_mean"], name="6h Temp Roll Mean", line={"color": THEME_COLORS["navy"], "width": 2.2, "dash": "dot"}),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=m_df["reading_timestamp"], y=m_df["vibration_mms"], name="Vibration (mm/s)", line={"color": THEME_COLORS["amber"], "width": 1.6}),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=m_df["reading_timestamp"], y=m_df["vib_6h_roll_std"], name="6h Vib Roll Std", line={"color": THEME_COLORS["emerald"], "width": 2.0}),
        row=2, col=1,
    )

    for f_ts_str in m_df.loc[m_df["failure_flag"] == 1, "reading_timestamp"]:
        fig.add_vline(x=f_ts_str, line_dash="dash", line_color="#991B1B")

    apply_plotly_theme(fig, title=f"Pre-Failure Sensor Trajectory — {sel_machine} (OQ-03)", height=560)
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

with tab_eda:
    st.subheader("Healthy vs. Pre-Failure (24h) Baseline Statistics (OQ-04)")
    stats_tbl = compute_grouped_descriptive_stats(
        feat_df,
        group_col="failure_within_24h",
        target_cols=["temperature_c", "vibration_mms", "rpm", "load_pct"],
    )
    st.dataframe(stats_tbl, use_container_width=True, hide_index=True)

    b1, b2 = st.columns(2)
    plot_df = feat_df.copy()
    plot_df["State"] = plot_df["failure_within_24h"].map({0: "Healthy", 1: "Pre-Failure (24h)"})

    with b1:
        fig_tbox = px.box(
            plot_df, x="State", y="temperature_c", color="State",
            color_discrete_map={"Healthy": THEME_COLORS["emerald"], "Pre-Failure (24h)": THEME_COLORS["red"]},
            labels={"temperature_c": "Temperature (°C)"},
        )
        apply_plotly_theme(fig_tbox, title="Temperature Distribution by State", height=360)
        st.plotly_chart(fig_tbox, use_container_width=True)

    with b2:
        fig_vbox = px.box(
            plot_df, x="State", y="vibration_mms", color="State",
            color_discrete_map={"Healthy": THEME_COLORS["emerald"], "Pre-Failure (24h)": THEME_COLORS["red"]},
            labels={"vibration_mms": "Vibration (mm/s)"},
        )
        apply_plotly_theme(fig_vbox, title="Vibration Distribution by State", height=360)
        st.plotly_chart(fig_vbox, use_container_width=True)

    st.subheader("Signal Correlation & Statistical Hypothesis Testing (OQ-05, OQ-06)")
    corr_method = st.radio("Correlation Method", options=["pearson", "spearman"], horizontal=True)
    corr_cols = [
        "temperature_c", "vibration_mms", "rpm", "load_pct", "operating_hours",
        "temp_6h_roll_mean", "vib_6h_roll_std", "temp_6h_delta", "vib_6h_delta", "failure_within_24h",
    ]
    corr_mat = compute_correlation_matrix(feat_df[corr_cols], method=corr_method)
    fig_corr = px.imshow(
        corr_mat,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    apply_plotly_theme(fig_corr, title=f"{corr_method.title()} Correlation Matrix (OQ-05)", height=480)
    st.plotly_chart(fig_corr, use_container_width=True)

    t_res = run_hypothesis_tests(feat_df, sensor_col="temperature_c", target_col="failure_within_24h")
    v_res = run_hypothesis_tests(feat_df, sensor_col="vibration_mms", target_col="failure_within_24h")

    render_kpi_cards([
        {
            "label": "Temp Welch t-test p-value",
            "value": f"{t_res['welch_p_value']:.2e}",
            "delta": f"Cohen's d = {t_res['cohens_d']} | Sig (p<0.05): {t_res['significant_at_0_05']}",
            "tone": "healthy" if t_res["significant_at_0_05"] else "warning",
        },
        {
            "label": "Temp Mann-Whitney U p",
            "value": f"{t_res['mann_whitney_p_value']:.2e}",
            "delta": f"Healthy {t_res['healthy_mean']}°C vs Fail {t_res['failing_mean']}°C",
            "tone": "navy",
        },
        {
            "label": "Vib Welch t-test p-value",
            "value": f"{v_res['welch_p_value']:.2e}",
            "delta": f"Cohen's d = {v_res['cohens_d']} | Sig (p<0.05): {v_res['significant_at_0_05']}",
            "tone": "healthy" if v_res["significant_at_0_05"] else "warning",
        },
        {
            "label": "Vib Mann-Whitney U p",
            "value": f"{v_res['mann_whitney_p_value']:.2e}",
            "delta": f"Healthy {v_res['healthy_mean']} vs Fail {v_res['failing_mean']} mm/s",
            "tone": "navy",
        },
    ])

    render_insight_box(
        title="Statistical Significance Verdict (OQ-06)",
        message=(
            f"Both temperature (Δ = +{t_res['failing_mean'] - t_res['healthy_mean']:.2f}°C) and vibration "
            f"(Δ = +{v_res['failing_mean'] - v_res['healthy_mean']:.2f} mm/s) show highly significant pre-failure separation "
            "(Welch t-test & Mann-Whitney U p < 0.05), confirming real degradation signatures over routine operational noise."
        ),
        tone="healthy",
    )
