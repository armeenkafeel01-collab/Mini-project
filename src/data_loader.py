"""
Cached SQLite data loaders, raw telemetry cleaning pipeline, and batch CSV validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src.db import PROJECT_ROOT, query_df

DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV_PATH = DATA_DIR / "sensor_readings_raw.csv"

REQUIRED_BATCH_COLS = [
    "machine_id",
    "temperature_c",
    "vibration_mms",
    "rpm",
    "load_pct",
    "operating_hours",
]

SENSOR_BOUNDS = {
    "temperature_c": (15.0, 140.0),
    "vibration_mms": (0.10, 25.00),
    "load_pct": (0.0, 100.0),
    "rpm": (0, 6000),
}


@st.cache_data(ttl=300, show_spinner=False)
def load_equipment_master() -> pd.DataFrame:
    """Load all rows from `equipment_master`."""
    return query_df("SELECT * FROM equipment_master ORDER BY machine_id;")


@st.cache_data(ttl=300, show_spinner=False)
def load_failure_modes() -> pd.DataFrame:
    """Load all rows from `failure_mode_catalog`."""
    return query_df("SELECT * FROM failure_mode_catalog ORDER BY failure_mode_id;")


@st.cache_data(ttl=300, show_spinner=False)
def load_sensor_readings() -> pd.DataFrame:
    """Load all hourly telemetry rows from `sensor_readings`."""
    return query_df("SELECT * FROM sensor_readings ORDER BY machine_id, reading_timestamp;")


@st.cache_data(ttl=300, show_spinner=False)
def load_maintenance_logs() -> pd.DataFrame:
    """Load maintenance history joined with failure mode catalog."""
    sql = """
    SELECT
        ml.*,
        em.machine_name,
        em.machine_type,
        em.shop_zone,
        fmc.failure_mode_name,
        fmc.primary_sensor_driver,
        fmc.severity_level
    FROM maintenance_logs ml
    INNER JOIN equipment_master em ON ml.machine_id = em.machine_id
    LEFT JOIN failure_mode_catalog fmc ON ml.failure_mode_id = fmc.failure_mode_id
    ORDER BY ml.maintenance_start;
    """
    return query_df(sql)


@st.cache_data(ttl=300, show_spinner=False)
def load_prediction_logs() -> pd.DataFrame:
    """Load model evaluation and prediction snapshots."""
    return query_df("SELECT * FROM prediction_logs ORDER BY eval_timestamp, machine_id;")


@st.cache_data(ttl=300, show_spinner=False)
def load_analytics_view() -> pd.DataFrame:
    """Load the 37-column joined analytical view `vw_equipment_analytics`."""
    return query_df("SELECT * FROM vw_equipment_analytics ORDER BY machine_id, reading_timestamp;")


@st.cache_data(ttl=300, show_spinner=False)
def load_raw_sensor_csv() -> pd.DataFrame:
    """Load raw uncleaned sensor telemetry CSV for data-quality audit comparison."""
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw sensor CSV not found at {RAW_CSV_PATH}")
    return pd.read_csv(RAW_CSV_PATH)


def clean_sensor_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean raw sensor telemetry by removing duplicate keys, handling RULE-03 physical outliers,
    and imputing missing sensor/rolling values per machine.

    Returns (cleaned_df, audit_summary).
    """
    df = raw_df.copy()
    initial_rows = len(df)
    initial_missing = int(df.isna().sum().sum())

    # 1. Remove exact duplicate (machine_id, reading_timestamp) keys
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["machine_id", "reading_timestamp"], keep="first").copy()
    duplicates_removed = int(before_dedup - len(df))

    # 2. Sort deterministically for temporal interpolation
    df = df.sort_values(["machine_id", "reading_timestamp"]).reset_index(drop=True)

    # 3. Detect & nullify out-of-bounds physical values (RULE-03) prior to interpolation
    outliers_handled = 0
    for col, (lo, hi) in SENSOR_BOUNDS.items():
        if col in df.columns:
            numeric_col = pd.to_numeric(df[col], errors="coerce")
            out_mask = (numeric_col < lo) | (numeric_col > hi)
            outliers_handled += int(out_mask.sum())
            numeric_col = numeric_col.mask(out_mask, np.nan)
            df[col] = numeric_col

    # 4. Impute missing numeric readings per machine via linear interpolation + bfill/ffill
    for col in ["temperature_c", "vibration_mms", "load_pct", "rpm", "operating_hours"]:
        if col in df.columns:
            df[col] = (
                df.groupby("machine_id", sort=False)[col]
                .transform(lambda s: s.interpolate(method="linear").bfill().ffill())
            )
    if "rpm" in df.columns:
        df["rpm"] = df["rpm"].round().astype(int)

    # 5. Recompute causal 6h rolling columns cleanly so rolling caches contain 0 NaNs
    df["temp_6h_roll_mean"] = (
        df.groupby("machine_id", sort=False)["temperature_c"]
        .transform(lambda s: s.rolling(window=6, min_periods=1).mean())
        .round(2)
    )
    df["vib_6h_roll_std"] = (
        df.groupby("machine_id", sort=False)["vibration_mms"]
        .transform(lambda s: s.rolling(window=6, min_periods=1).std().fillna(0.0))
        .round(3)
    )

    audit = {
        "raw_rows": initial_rows,
        "clean_rows": len(df),
        "raw_missing_cells": initial_missing,
        "duplicates_removed": duplicates_removed,
        "outliers_handled": outliers_handled,
        "post_clean_missing_cells": int(df.isna().sum().sum()),
    }
    return df, audit


def validate_batch_csv(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate uploaded CSV batch against RULE-08 schema and RULE-03 physical bounds."""
    if df is None or df.empty:
        return False, "Uploaded CSV contains zero rows."

    missing_cols = [c for c in REQUIRED_BATCH_COLS if c not in df.columns]
    if missing_cols:
        return False, f"Missing required column(s): {', '.join(missing_cols)}"

    for col in ["temperature_c", "vibration_mms", "rpm", "load_pct", "operating_hours"]:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.isna().any():
            return False, f"Column '{col}' contains missing or non-numeric values."

    for col, (lo, hi) in SENSOR_BOUNDS.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        if ((vals < lo) | (vals > hi)).any():
            return False, f"Column '{col}' has values outside RULE-03 allowed bounds [{lo}, {hi}]."

    if (pd.to_numeric(df["operating_hours"], errors="coerce") < 0).any():
        return False, "Column 'operating_hours' cannot be negative."

    return True, f"Valid batch: {len(df)} rows passed schema & RULE-03 checks."
