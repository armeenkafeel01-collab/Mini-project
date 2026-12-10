"""
Causal rolling and lag feature engineering for equipment sensor telemetry.

All window computations strictly group by `machine_id`, sort chronologically by
`reading_timestamp`, and use trailing windows so zero future information leaks.
"""

from __future__ import annotations

import pandas as pd

ML_FEATURE_COLS = [
    "temperature_c",
    "vibration_mms",
    "rpm",
    "load_pct",
    "operating_hours",
    "temp_6h_roll_mean",
    "vib_6h_roll_std",
    "temp_12h_roll_mean",
    "vib_12h_roll_mean",
    "temp_6h_delta",
    "vib_6h_delta",
    "temp_utilization_pct",
    "vib_utilization_pct",
]


def engineer_rolling_features(
    df: pd.DataFrame,
    rated_temp_col: str = "rated_max_temp_c",
    rated_vib_col: str = "rated_max_vib_mms",
) -> pd.DataFrame:
    """Compute causal per-machine rolling averages, dispersion, deltas, and utilization ratios."""
    out = df.copy()
    if "reading_timestamp" in out.columns:
        out = out.sort_values(["machine_id", "reading_timestamp"]).reset_index(drop=True)
    else:
        out = out.sort_values(["machine_id"]).reset_index(drop=True)

    grp = out.groupby("machine_id", sort=False)

    out["temp_6h_roll_mean"] = grp["temperature_c"].transform(lambda s: s.rolling(6, min_periods=1).mean()).round(3)
    out["vib_6h_roll_std"] = grp["vibration_mms"].transform(lambda s: s.rolling(6, min_periods=1).std().fillna(0.0)).round(4)

    out["temp_12h_roll_mean"] = grp["temperature_c"].transform(lambda s: s.rolling(12, min_periods=1).mean()).round(3)
    out["vib_12h_roll_mean"] = grp["vibration_mms"].transform(lambda s: s.rolling(12, min_periods=1).mean()).round(4)

    out["temp_6h_delta"] = (out["temperature_c"] - grp["temperature_c"].shift(6).fillna(out["temperature_c"])).round(3)
    out["vib_6h_delta"] = (out["vibration_mms"] - grp["vibration_mms"].shift(6).fillna(out["vibration_mms"])).round(4)

    if rated_temp_col in out.columns:
        out["temp_utilization_pct"] = ((out["temperature_c"] / out[rated_temp_col]) * 100.0).round(2)
    elif "temp_utilization_pct" not in out.columns:
        out["temp_utilization_pct"] = ((out["temperature_c"] / 90.0) * 100.0).round(2)

    if rated_vib_col in out.columns:
        out["vib_utilization_pct"] = ((out["vibration_mms"] / out[rated_vib_col]) * 100.0).round(2)
    elif "vib_utilization_pct" not in out.columns:
        out["vib_utilization_pct"] = ((out["vibration_mms"] / 5.5) * 100.0).round(2)

    return out
