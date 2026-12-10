"""
UI-04: Failure Forecasting ML Insights, Model Comparison & Interactive Threshold Tuning.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ml_model import evaluate_holdout_metrics, load_model_bundle
from src.ui import (
    THEME_COLORS,
    apply_plotly_theme,
    init_shared_sidebar_filters,
    render_insight_box,
    render_kpi_cards,
    render_tailwind_header,
)

st.set_page_config(page_title="ML Failure Forecasting", page_icon="🤖", layout="wide")

render_tailwind_header(
    title="Failure Forecasting ML Performance & Diagnostics",
    subtitle="Compare Logistic Regression baseline vs. Random Forest on chronological holdout data & calibrate alert thresholds (OQ-05, OQ-08).",
    badge="UI-04 • ML Forecasting",
)

init_shared_sidebar_filters()
bundle = load_model_bundle()

c_top1, c_top2 = st.columns([1, 2])
with c_top1:
    model_choice = st.selectbox("Model to Inspect", options=["Random Forest (rf_v1.0)", "Logistic Regression (Baseline)"])
with c_top2:
    eval_threshold = st.slider("Evaluation Decision Threshold", min_value=0.30, max_value=0.90, value=0.50, step=0.05)

model_key = "rf" if "Random Forest" in model_choice else "logreg"
metrics = evaluate_holdout_metrics(bundle, threshold=eval_threshold, model_key=model_key)

render_kpi_cards([
    {
        "label": "Recall (Sensitivity)",
        "value": f"{metrics['recall'] * 100:.1f}%",
        "delta": "Target >= 85% (BR-09)" if metrics["recall"] >= 0.85 else "Below 85% target",
        "tone": "healthy" if metrics["recall"] >= 0.85 else "warning",
    },
    {
        "label": "Precision",
        "value": f"{metrics['precision'] * 100:.1f}%",
        "delta": f"FP = {metrics['fp']} False Alarms",
        "tone": "navy",
    },
    {
        "label": "F1-Score",
        "value": f"{metrics['f1']:.3f}",
        "delta": f"Cutoff = {eval_threshold:.2f}",
        "tone": "navy",
    },
    {
        "label": "ROC-AUC",
        "value": f"{metrics['roc_auc']:.3f}",
        "delta": "Target >= 0.85 (BR-09)",
        "tone": "healthy" if metrics["roc_auc"] >= 0.85 else "warning",
    },
])

col1, col2 = st.columns(2)

with col1:
    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=bundle["roc_rf"]["fpr"], y=bundle["roc_rf"]["tpr"],
            mode="lines", name="Random Forest (rf_v1.0)",
            line={"color": THEME_COLORS["navy"], "width": 2.6},
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=bundle["roc_logreg"]["fpr"], y=bundle["roc_logreg"]["tpr"],
            mode="lines", name="Logistic Regression (Baseline)",
            line={"color": THEME_COLORS["amber"], "width": 2.0, "dash": "dash"},
        )
    )
    fig_roc.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Chance", line={"color": "#94A3B8", "dash": "dot"})
    )
    apply_plotly_theme(fig_roc, title="Holdout ROC Curve Comparison (OQ-08)", height=400)
    fig_roc.update_xaxes(title_text="False Positive Rate")
    fig_roc.update_yaxes(title_text="True Positive Rate (Recall)")
    st.plotly_chart(fig_roc, use_container_width=True)

with col2:
    cm_matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    fig_cm = px.imshow(
        cm_matrix,
        x=["Predicted Healthy (0)", "Predicted Failure (1)"],
        y=["Actual Healthy (0)", "Actual Failure (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
    )
    apply_plotly_theme(fig_cm, title=f"Holdout Confusion Matrix (Threshold = {eval_threshold:.2f})", height=400)
    st.plotly_chart(fig_cm, use_container_width=True)

fi_df = pd.DataFrame(bundle["feature_importance"]).sort_values("importance", ascending=True)
fig_fi = px.bar(
    fi_df,
    x="importance",
    y="feature",
    orientation="h",
    color_discrete_sequence=[THEME_COLORS["navy"]],
    labels={"importance": "Random Forest Feature Importance", "feature": "Sensor / Rolling Feature"},
)
apply_plotly_theme(fig_fi, title="Top Predictive Features Driving Failure Forecasts (OQ-05)", height=420)
st.plotly_chart(fig_fi, use_container_width=True)

st.subheader("Baseline vs. Champion Holdout Benchmark (Default Threshold = 0.50)")
st.dataframe(pd.DataFrame(bundle["comparison"]), use_container_width=True, hide_index=True)

render_insight_box(
    title="Threshold Trade-Off Summary (HMW-07 / BR-09)",
    message=(
        f"At threshold {eval_threshold:.2f}, {model_choice} catches {metrics['tp']} of {metrics['tp'] + metrics['fn']} true "
        f"24h pre-failure cases (Recall = {metrics['recall'] * 100:.1f}%) with {metrics['fp']} false positives."
    ),
    tone="healthy" if metrics["recall"] >= 0.85 else "warning",
)
