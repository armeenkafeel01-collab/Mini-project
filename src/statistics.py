"""
Statistical diagnostics, KPI formulas, correlation analysis, hypothesis tests, and repair deltas.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from scipy import stats


def compute_utilization_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute KPI-04 thermal utilization % and KPI-05 vibration utilization %."""
    out = df.copy()
    out["temp_utilization_pct"] = ((out["temperature_c"] / out["rated_max_temp_c"]) * 100.0).round(2)
    out["vib_utilization_pct"] = ((out["vibration_mms"] / out["rated_max_vib_mms"]) * 100.0).round(2)
    return out


def summarize_fleet_health(fleet_df: pd.DataFrame, threshold: float = 0.70) -> Dict[str, Any]:
    """Aggregate fleet risk counts across Low (<0.30), Medium (0.30-0.69), High (>=0.70) & alert cutoff."""
    if fleet_df.empty:
        return {
            "total_machines": 0,
            "low_risk_count": 0,
            "medium_risk_count": 0,
            "high_risk_count": 0,
            "alert_count": 0,
            "avg_risk_prob": 0.0,
        }

    probs = pd.to_numeric(fleet_df["predicted_prob"], errors="coerce").fillna(0.0)
    return {
        "total_machines": int(len(fleet_df)),
        "low_risk_count": int((probs < 0.30).sum()),
        "medium_risk_count": int(((probs >= 0.30) & (probs < 0.70)).sum()),
        "high_risk_count": int((probs >= 0.70).sum()),
        "alert_count": int((probs >= threshold).sum()),
        "avg_risk_prob": float(round(probs.mean(), 4)),
    }


def compute_failure_mode_pareto(maint_df: pd.DataFrame) -> pd.DataFrame:
    """Rank corrective failure modes by frequency and cumulative percentage (KPI-09)."""
    if maint_df.empty:
        return pd.DataFrame(columns=["failure_mode_name", "count", "pct", "cum_pct"])

    subset = maint_df.copy()
    if "maintenance_type" in subset.columns:
        subset = subset[subset["maintenance_type"] == "Corrective"]
    subset = subset[subset["failure_mode_name"].notna()]

    if subset.empty:
        return pd.DataFrame(columns=["failure_mode_name", "count", "pct", "cum_pct"])

    counts = (
        subset.groupby("failure_mode_name", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    total = float(counts["count"].sum())
    counts["pct"] = ((counts["count"] / total) * 100.0).round(2)
    counts["cum_pct"] = counts["pct"].cumsum().round(2)
    counts.loc[counts.index[-1], "cum_pct"] = 100.0
    return counts


def compute_grouped_descriptive_stats(
    df: pd.DataFrame,
    group_col: str = "failure_within_24h",
    target_cols: Iterable[str] = ("temperature_c", "vibration_mms", "rpm", "load_pct"),
) -> pd.DataFrame:
    """Compute Mean, Median, SD, IQR, and 95th percentile partitioned by group_col (OQ-04)."""
    records: List[Dict[str, Any]] = []
    for grp_val, grp_df in df.groupby(group_col):
        for col in target_cols:
            if col not in grp_df.columns:
                continue
            vals = pd.to_numeric(grp_df[col], errors="coerce").dropna()
            if vals.empty:
                continue
            q75 = float(np.percentile(vals, 75))
            q25 = float(np.percentile(vals, 25))
            records.append({
                "group": grp_val,
                "group_label": "Pre-Failure (24h)" if grp_val == 1 else "Healthy",
                "metric": col,
                "count": int(len(vals)),
                "mean": round(float(vals.mean()), 3),
                "median": round(float(vals.median()), 3),
                "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 3),
                "iqr": round(q75 - q25, 3),
                "p95": round(float(np.percentile(vals, 95)), 3),
            })
    return pd.DataFrame(records)


def compute_correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Compute Pearson or Spearman correlation matrix across numeric columns (OQ-05)."""
    numeric_df = df.select_dtypes(include=[np.number])
    return numeric_df.corr(method=method).round(4)


def run_hypothesis_tests(
    df: pd.DataFrame,
    sensor_col: str = "temperature_c",
    target_col: str = "failure_within_24h",
) -> Dict[str, Any]:
    """Run Welch's t-test and Mann-Whitney U test comparing failure vs. healthy distributions (OQ-06)."""
    healthy = pd.to_numeric(df.loc[df[target_col] == 0, sensor_col], errors="coerce").dropna().to_numpy()
    failing = pd.to_numeric(df.loc[df[target_col] == 1, sensor_col], errors="coerce").dropna().to_numpy()

    if len(healthy) < 2 or len(failing) < 2:
        return {
            "sensor": sensor_col,
            "healthy_n": int(len(healthy)),
            "failing_n": int(len(failing)),
            "healthy_mean": 0.0,
            "failing_mean": 0.0,
            "welch_stat": 0.0,
            "welch_p_value": 1.0,
            "mann_whitney_stat": 0.0,
            "mann_whitney_p_value": 1.0,
            "cohens_d": 0.0,
            "significant_at_0_05": False,
        }

    t_stat, t_p = stats.ttest_ind(failing, healthy, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(failing, healthy, alternative="two-sided")

    pooled_sd = np.sqrt(((len(failing) - 1) * np.var(failing, ddof=1) + (len(healthy) - 1) * np.var(healthy, ddof=1)) / (len(failing) + len(healthy) - 2))
    cohens_d = float((np.mean(failing) - np.mean(healthy)) / pooled_sd) if pooled_sd > 0 else 0.0

    return {
        "sensor": sensor_col,
        "healthy_n": int(len(healthy)),
        "failing_n": int(len(failing)),
        "healthy_mean": round(float(np.mean(healthy)), 3),
        "failing_mean": round(float(np.mean(failing)), 3),
        "welch_stat": round(float(t_stat), 4),
        "welch_p_value": float(t_p),
        "mann_whitney_stat": round(float(u_stat), 2),
        "mann_whitney_p_value": float(u_p),
        "cohens_d": round(cohens_d, 3),
        "significant_at_0_05": bool((t_p < 0.05) and (u_p < 0.05)),
    }


def compute_pre_post_maintenance_delta(
    pre_temps: np.ndarray,
    post_temps: np.ndarray,
    pre_vibs: np.ndarray,
    post_vibs: np.ndarray,
) -> Dict[str, float]:
    """Compute pre- vs. post-maintenance mean temperature and vibration changes (OQ-10)."""
    pre_t = float(np.mean(pre_temps)) if len(pre_temps) > 0 else 0.0
    post_t = float(np.mean(post_temps)) if len(post_temps) > 0 else 0.0
    pre_v = float(np.mean(pre_vibs)) if len(pre_vibs) > 0 else 0.0
    post_v = float(np.mean(post_vibs)) if len(post_vibs) > 0 else 0.0
    return {
        "pre_temp_mean": round(pre_t, 3),
        "post_temp_mean": round(post_t, 3),
        "temp_delta_c": round(post_t - pre_t, 3),
        "pre_vib_mean": round(pre_v, 3),
        "post_vib_mean": round(post_v, 3),
        "vib_delta_mms": round(post_v - pre_v, 3),
    }


def summarize_repair_effectiveness(sensor_df: pd.DataFrame, maint_df: pd.DataFrame) -> pd.DataFrame:
    """Compare 24h pre- vs. post-repair telemetry across all corrective maintenance events."""
    if sensor_df.empty or maint_df.empty:
        return pd.DataFrame()

    s_df = sensor_df.copy()
    s_df["ts"] = pd.to_datetime(s_df["reading_timestamp"])
    corr = maint_df[maint_df["maintenance_type"] == "Corrective"].copy()
    rows: List[Dict[str, Any]] = []

    for _, log in corr.iterrows():
        m_id = log["machine_id"]
        t_start = pd.to_datetime(log["maintenance_start"])
        t_end = pd.to_datetime(log["maintenance_end"])
        m_sub = s_df[s_df["machine_id"] == m_id]

        pre_win = m_sub[(m_sub["ts"] >= t_start - pd.Timedelta(hours=24)) & (m_sub["ts"] <= t_start)]
        post_win = m_sub[(m_sub["ts"] >= t_end) & (m_sub["ts"] <= t_end + pd.Timedelta(hours=24))]
        if pre_win.empty or post_win.empty:
            continue

        deltas = compute_pre_post_maintenance_delta(
            pre_win["temperature_c"].to_numpy(),
            post_win["temperature_c"].to_numpy(),
            pre_win["vibration_mms"].to_numpy(),
            post_win["vibration_mms"].to_numpy(),
        )
        rows.append({
            "log_id": log["log_id"],
            "machine_id": m_id,
            "machine_name": log.get("machine_name", m_id),
            "failure_mode_name": log.get("failure_mode_name", "Unknown"),
            "downtime_hours": float(log["downtime_hours"]),
            **deltas,
        })
    return pd.DataFrame(rows)
