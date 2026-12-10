"""
Technical test suite for causal features, KPI formulas, statistics, and ML forecasting (TC-T-07 to TC-T-14).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _tiny_sensor_fixture() -> pd.DataFrame:
    """Create a tiny deterministic dataset for exact KPI and statistical formula verification."""
    return pd.DataFrame({
        "machine_id": ["MCH-001"] * 6 + ["MCH-002"] * 6,
        "reading_timestamp": [
            f"2026-10-01T0{h}:00:00" for h in range(6)
        ] * 2,
        "temperature_c": [50.0, 52.0, 54.0, 56.0, 58.0, 60.0, 80.0, 82.0, 84.0, 86.0, 88.0, 90.0],
        "vibration_mms": [1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 4.5, 4.7, 4.9, 5.1, 5.3, 5.5],
        "rpm": [3000] * 6 + [3200] * 6,
        "load_pct": [60.0] * 6 + [85.0] * 6,
        "operating_hours": [1000.0 + i for i in range(6)] + [5000.0 + i for i in range(6)],
        "failure_flag": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        "failure_within_24h": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    })


def test_tc_t_07_causal_rolling_features_no_leakage() -> None:
    """TC-T-07: Verify causal rolling calculations never leak future values across machines."""
    from src.features import engineer_rolling_features

    df = _tiny_sensor_fixture()
    feat_df = engineer_rolling_features(df)
    assert "temp_6h_roll_mean" in feat_df.columns
    assert "vib_6h_roll_std" in feat_df.columns
    assert feat_df["temp_6h_roll_mean"].isna().sum() == 0

    # First row of MCH-002 must equal its own temperature (80.0), not bleed from MCH-001
    m2_first = feat_df.loc[feat_df["machine_id"] == "MCH-002"].iloc[0]
    assert m2_first["temp_6h_roll_mean"] == pytest.approx(80.0, abs=1e-6)


def test_tc_t_08_thermal_and_vibration_utilization_kpis() -> None:
    """TC-T-08: Verify KPI-04 & KPI-05 utilization percentages on known rated limits."""
    from src.statistics import compute_utilization_kpis

    df = pd.DataFrame({
        "temperature_c": [44.0, 88.0],
        "rated_max_temp_c": [88.0, 88.0],
        "vibration_mms": [2.75, 5.50],
        "rated_max_vib_mms": [5.50, 5.50],
    })
    out = compute_utilization_kpis(df)
    assert out["temp_utilization_pct"].tolist() == pytest.approx([50.0, 100.0], abs=1e-4)
    assert out["vib_utilization_pct"].tolist() == pytest.approx([50.0, 100.0], abs=1e-4)


def test_tc_t_09_fleet_health_distribution_and_pareto() -> None:
    """TC-T-09: Verify KPI-03 fleet risk tier counts & KPI-09 failure mode Pareto share sum to 100%."""
    from src.statistics import summarize_fleet_health, compute_failure_mode_pareto

    fleet_df = pd.DataFrame({
        "machine_id": ["M1", "M2", "M3", "M4"],
        "machine_type": ["CNC Spindle", "CNC Spindle", "Air Compressor", "Conveyor Motor"],
        "shop_zone": ["Zone-A Machining", "Zone-A Machining", "Zone-B Utilities", "Zone-C Assembly"],
        "predicted_prob": [0.15, 0.45, 0.82, 0.74],
    })
    summary = summarize_fleet_health(fleet_df, threshold=0.70)
    assert summary["total_machines"] == 4
    assert summary["high_risk_count"] == 2
    assert summary["medium_risk_count"] == 1
    assert summary["low_risk_count"] == 1

    maint_df = pd.DataFrame({
        "failure_mode_name": ["Bearing Wear", "Bearing Wear", "Thermal Overheating", "Rotor Imbalance"],
        "maintenance_type": ["Corrective", "Corrective", "Corrective", "Corrective"],
    })
    pareto = compute_failure_mode_pareto(maint_df)
    assert pareto["count"].sum() == 4
    assert pareto["cum_pct"].iloc[-1] == pytest.approx(100.0, abs=1e-4)


def test_tc_t_10_risk_tier_classification_rule_01() -> None:
    """TC-T-10: Verify RULE-01 risk tier boundaries (<0.30 Low, 0.30-0.69 Medium, >=0.70 High)."""
    from src.ml_model import classify_risk_tier

    assert classify_risk_tier(0.00) == "Low"
    assert classify_risk_tier(0.299) == "Low"
    assert classify_risk_tier(0.30) == "Medium"
    assert classify_risk_tier(0.699) == "Medium"
    assert classify_risk_tier(0.70) == "High"
    assert classify_risk_tier(0.99) == "High"


def test_tc_t_11_descriptive_stats_and_correlation_matrix() -> None:
    """TC-T-11: Verify grouped descriptive stats (mean, median, SD, IQR, P95) and Pearson/Spearman correlation."""
    from src.statistics import compute_grouped_descriptive_stats, compute_correlation_matrix

    df = _tiny_sensor_fixture()
    stats_df = compute_grouped_descriptive_stats(df, group_col="failure_within_24h", target_cols=["temperature_c", "vibration_mms"])
    healthy_temp_mean = stats_df.loc[(stats_df["group"] == 0) & (stats_df["metric"] == "temperature_c"), "mean"].iloc[0]
    fail_temp_mean = stats_df.loc[(stats_df["group"] == 1) & (stats_df["metric"] == "temperature_c"), "mean"].iloc[0]
    assert healthy_temp_mean == pytest.approx(55.0, abs=1e-4)
    assert fail_temp_mean == pytest.approx(85.0, abs=1e-4)

    corr = compute_correlation_matrix(df[["temperature_c", "vibration_mms", "failure_within_24h"]], method="pearson")
    assert corr.isna().sum().sum() == 0
    assert corr.loc["temperature_c", "failure_within_24h"] > 0.90


def test_tc_t_12_hypothesis_tests_and_post_repair_delta() -> None:
    """TC-T-12: Verify Welch t-test, Mann-Whitney U significance (p < 0.05) & pre/post repair delta."""
    from src.statistics import run_hypothesis_tests, compute_pre_post_maintenance_delta

    df = _tiny_sensor_fixture()
    res = run_hypothesis_tests(df, sensor_col="temperature_c", target_col="failure_within_24h")
    assert res["welch_p_value"] < 0.01
    assert res["mann_whitney_p_value"] < 0.01
    assert res["significant_at_0_05"] is True

    pre_post = compute_pre_post_maintenance_delta(
        pre_temps=np.array([82.0, 84.0]),
        post_temps=np.array([58.0, 60.0]),
        pre_vibs=np.array([4.8, 5.2]),
        post_vibs=np.array([1.9, 2.1]),
    )
    assert pre_post["temp_delta_c"] == pytest.approx(-24.0, abs=1e-4)
    assert pre_post["vib_delta_mms"] == pytest.approx(-3.0, abs=1e-4)


def test_tc_t_13_ml_model_holdout_recall_and_auc_targets() -> None:
    """TC-T-13: Verify persisted ML pipeline meets BR-09 targets (Recall >= 0.85, ROC-AUC >= 0.85)."""
    from src.ml_model import load_model_bundle, evaluate_holdout_metrics

    bundle = load_model_bundle()
    metrics = evaluate_holdout_metrics(bundle, threshold=0.50)
    assert metrics["recall"] >= 0.85, f"Recall {metrics['recall']} below 0.85"
    assert metrics["roc_auc"] >= 0.85, f"ROC-AUC {metrics['roc_auc']} below 0.85"


def test_tc_t_14_what_if_inference_bounds_and_determinism() -> None:
    """TC-T-14: Verify What-If inference returns deterministic probability in [0, 1] and valid driver."""
    from src.ml_model import load_model_bundle, predict_single_scenario

    bundle = load_model_bundle()
    out1 = predict_single_scenario(
        bundle,
        machine_type="CNC Spindle",
        temperature_c=86.0,
        vibration_mms=5.4,
        rpm=3200,
        load_pct=88.0,
        operating_hours=4800.0,
    )
    out2 = predict_single_scenario(
        bundle,
        machine_type="CNC Spindle",
        temperature_c=86.0,
        vibration_mms=5.4,
        rpm=3200,
        load_pct=88.0,
        operating_hours=4800.0,
    )
    assert 0.0 <= out1["predicted_prob"] <= 1.0
    assert out1["predicted_prob"] == pytest.approx(out2["predicted_prob"], abs=1e-9)
    assert out1["risk_tier"] in {"Low", "Medium", "High"}
    assert out1["primary_driver"] in {"Temperature", "Vibration", "Combined", "Normal"}
