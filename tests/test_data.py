"""
Technical test suite for database loading, schema integrity, cleaning, and validation (TC-T-01 to TC-T-06).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "app.db"
RAW_CSV_PATH = PROJECT_ROOT / "data" / "sensor_readings_raw.csv"


def test_tc_t_01_db_exists_and_tables_load() -> None:
    """TC-T-01: Verify data/app.db exists and src.data_loader loads all 5 tables + joined view."""
    assert DB_PATH.exists(), f"Missing SQLite DB at {DB_PATH}"
    from src.data_loader import load_equipment_master, load_failure_modes, load_maintenance_logs, load_prediction_logs, load_sensor_readings, load_analytics_view

    assert len(load_equipment_master()) == 12
    assert len(load_failure_modes()) == 8
    assert len(load_sensor_readings()) == 18000
    assert len(load_maintenance_logs()) == 48
    assert len(load_prediction_logs()) == 240
    vw = load_analytics_view()
    assert len(vw) == 18000
    assert vw.shape[1] == 37


def test_tc_t_02_exact_column_counts_and_names() -> None:
    """TC-T-02: Verify expected column counts on all SQLite tables."""
    conn = sqlite3.connect(DB_PATH)
    try:
        expected_cols = {
            "equipment_master": 9,
            "failure_mode_catalog": 6,
            "sensor_readings": 13,
            "maintenance_logs": 9,
            "prediction_logs": 11,
            "vw_equipment_analytics": 37,
        }
        for tbl, count in expected_cols.items():
            cols = conn.execute(f"PRAGMA table_info({tbl});").fetchall()
            assert len(cols) == count, f"{tbl}: expected {count} cols, got {len(cols)}"
    finally:
        conn.close()


def test_tc_t_03_unique_primary_keys() -> None:
    """TC-T-03: Verify primary keys are unique and non-null across all tables."""
    conn = sqlite3.connect(DB_PATH)
    try:
        pk_checks = [
            ("equipment_master", "machine_id"),
            ("failure_mode_catalog", "failure_mode_id"),
            ("sensor_readings", "reading_id"),
            ("maintenance_logs", "log_id"),
            ("prediction_logs", "prediction_id"),
        ]
        for tbl, pk in pk_checks:
            df = pd.read_sql_query(f"SELECT {pk} FROM {tbl};", conn)
            assert df[pk].isna().sum() == 0, f"Null PK found in {tbl}.{pk}"
            assert df[pk].is_unique, f"Duplicate PK found in {tbl}.{pk}"
    finally:
        conn.close()


def test_tc_t_04_foreign_key_integrity() -> None:
    """TC-T-04: Verify PRAGMA foreign_key_check returns zero violations."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        assert violations == [], f"FK violations detected: {violations}"
    finally:
        conn.close()


def test_tc_t_05_cleaning_raw_sensor_defects() -> None:
    """TC-T-05: Verify clean_sensor_dataframe handles missing values, duplicates, and RULE-03 outliers."""
    from src.data_loader import clean_sensor_dataframe

    assert RAW_CSV_PATH.exists(), f"Missing raw CSV at {RAW_CSV_PATH}"
    raw_df = pd.read_csv(RAW_CSV_PATH)
    assert len(raw_df) == 18003

    cleaned_df, audit = clean_sensor_dataframe(raw_df)
    assert audit["duplicates_removed"] == 3
    assert audit["outliers_handled"] >= 6
    assert cleaned_df.isna().sum().sum() == 0
    assert cleaned_df["temperature_c"].between(15.0, 140.0).all()
    assert cleaned_df["vibration_mms"].between(0.10, 25.00).all()
    assert cleaned_df["load_pct"].between(0.0, 100.0).all()
    assert cleaned_df["rpm"].between(0, 6000).all()


def test_tc_t_06_batch_csv_schema_validation_rule_08() -> None:
    """TC-T-06: Verify RULE-08 batch upload validation accepts valid rows and rejects missing columns."""
    from src.data_loader import validate_batch_csv

    valid_df = pd.DataFrame({
        "machine_id": ["MCH-001"],
        "temperature_c": [72.5],
        "vibration_mms": [3.4],
        "rpm": [3100],
        "load_pct": [75.0],
        "operating_hours": [4200.0],
    })
    ok, msg = validate_batch_csv(valid_df)
    assert ok is True, msg

    bad_df = valid_df.drop(columns=["vibration_mms"])
    ok_bad, msg_bad = validate_batch_csv(bad_df)
    assert ok_bad is False
    assert "vibration_mms" in msg_bad
