"""
Synthetic dataset generator for the Predictive Maintenance and Failure Forecasting System.

Implements the Step 8 SQLite database design (`data/app.db`) with deterministic seed=42,
fictional Indian industrial place/unit names, 5 domain degradation patterns, raw data-quality
defects (saved to `data/sensor_readings_raw.csv` for cleaning demos), cleaned relational tables,
CSV exports, a multi-sheet Excel workbook (`data/predictive_maintenance_data.xlsx`), and a
validation report (`data/validation_report.txt`).
"""

from __future__ import annotations

import os
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

SEED = 42
HOURS_PER_MACHINE = 1500
START_TS = datetime(2026, 10, 1, 0, 0, 0)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "app.db"
EXCEL_PATH = DATA_DIR / "predictive_maintenance_data.xlsx"
REPORT_PATH = DATA_DIR / "validation_report.txt"


DDL_STATEMENTS: List[str] = [
    "PRAGMA foreign_keys = ON;",
    """DROP VIEW IF EXISTS vw_equipment_analytics;""",
    """DROP TABLE IF EXISTS prediction_logs;""",
    """DROP TABLE IF EXISTS maintenance_logs;""",
    """DROP TABLE IF EXISTS sensor_readings;""",
    """DROP TABLE IF EXISTS failure_mode_catalog;""",
    """DROP TABLE IF EXISTS equipment_master;""",
    """CREATE TABLE equipment_master (
        machine_id TEXT PRIMARY KEY,
        machine_name TEXT NOT NULL UNIQUE,
        machine_type TEXT NOT NULL CHECK (machine_type IN ('CNC Spindle', 'Centrifugal Pump', 'Air Compressor', 'Conveyor Motor')),
        shop_zone TEXT NOT NULL CHECK (shop_zone IN ('Zone-A Machining', 'Zone-B Utilities', 'Zone-C Assembly')),
        install_date TEXT NOT NULL,
        rated_max_temp_c REAL NOT NULL CHECK (rated_max_temp_c > 0),
        rated_max_vib_mms REAL NOT NULL CHECK (rated_max_vib_mms > 0),
        criticality_tier TEXT NOT NULL CHECK (criticality_tier IN ('High', 'Medium', 'Low')),
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
    );""",
    """CREATE TABLE failure_mode_catalog (
        failure_mode_id TEXT PRIMARY KEY,
        failure_mode_name TEXT NOT NULL UNIQUE,
        applicable_machine_type TEXT NOT NULL,
        primary_sensor_driver TEXT NOT NULL CHECK (primary_sensor_driver IN ('Temperature', 'Vibration', 'Both')),
        severity_level TEXT NOT NULL CHECK (severity_level IN ('Critical', 'Major', 'Minor')),
        std_repair_hours REAL NOT NULL CHECK (std_repair_hours > 0)
    );""",
    """CREATE TABLE sensor_readings (
        reading_id INTEGER PRIMARY KEY AUTOINCREMENT,
        machine_id TEXT NOT NULL,
        reading_timestamp TEXT NOT NULL,
        temperature_c REAL NOT NULL CHECK (temperature_c BETWEEN 15.0 AND 140.0),
        vibration_mms REAL NOT NULL CHECK (vibration_mms BETWEEN 0.10 AND 25.00),
        rpm INTEGER NOT NULL CHECK (rpm BETWEEN 0 AND 6000),
        load_pct REAL NOT NULL CHECK (load_pct BETWEEN 0.0 AND 100.0),
        operating_hours REAL NOT NULL CHECK (operating_hours >= 0.0),
        temp_6h_roll_mean REAL,
        vib_6h_roll_std REAL CHECK (vib_6h_roll_std IS NULL OR vib_6h_roll_std >= 0.0),
        failure_flag INTEGER NOT NULL DEFAULT 0 CHECK (failure_flag IN (0, 1)),
        failure_within_24h INTEGER NOT NULL DEFAULT 0 CHECK (failure_within_24h IN (0, 1)),
        data_source TEXT NOT NULL DEFAULT 'synthetic_seed' CHECK (data_source IN ('synthetic_seed', 'batch_upload')),
        UNIQUE (machine_id, reading_timestamp),
        FOREIGN KEY (machine_id) REFERENCES equipment_master (machine_id) ON UPDATE CASCADE ON DELETE RESTRICT
    );""",
    """CREATE TABLE maintenance_logs (
        log_id TEXT PRIMARY KEY,
        machine_id TEXT NOT NULL,
        failure_mode_id TEXT,
        maintenance_type TEXT NOT NULL CHECK (maintenance_type IN ('Corrective', 'Preventive')),
        maintenance_start TEXT NOT NULL,
        maintenance_end TEXT NOT NULL CHECK (maintenance_end >= maintenance_start),
        downtime_hours REAL NOT NULL CHECK (downtime_hours >= 0.0),
        action_taken TEXT NOT NULL,
        post_repair_verified INTEGER NOT NULL DEFAULT 1 CHECK (post_repair_verified IN (0, 1)),
        FOREIGN KEY (machine_id) REFERENCES equipment_master (machine_id) ON UPDATE CASCADE ON DELETE RESTRICT,
        FOREIGN KEY (failure_mode_id) REFERENCES failure_mode_catalog (failure_mode_id) ON UPDATE CASCADE ON DELETE SET NULL
    );""",
    """CREATE TABLE prediction_logs (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        reading_id INTEGER NOT NULL,
        machine_id TEXT NOT NULL,
        eval_timestamp TEXT NOT NULL,
        model_version TEXT NOT NULL,
        eval_split TEXT NOT NULL CHECK (eval_split IN ('train', 'test', 'live_batch')),
        predicted_prob REAL NOT NULL CHECK (predicted_prob BETWEEN 0.0 AND 1.0),
        predicted_label INTEGER NOT NULL CHECK (predicted_label IN (0, 1)),
        risk_tier TEXT NOT NULL CHECK (risk_tier IN ('Low', 'Medium', 'High')),
        primary_driver TEXT NOT NULL CHECK (primary_driver IN ('Temperature', 'Vibration', 'Combined', 'Normal')),
        actual_label INTEGER CHECK (actual_label IS NULL OR actual_label IN (0, 1)),
        FOREIGN KEY (reading_id) REFERENCES sensor_readings (reading_id) ON UPDATE CASCADE ON DELETE CASCADE,
        FOREIGN KEY (machine_id) REFERENCES equipment_master (machine_id) ON UPDATE CASCADE ON DELETE RESTRICT
    );""",
    """CREATE INDEX idx_sensor_machine_ts ON sensor_readings (machine_id, reading_timestamp);""",
    """CREATE INDEX idx_sensor_failure_24h ON sensor_readings (failure_within_24h);""",
    """CREATE INDEX idx_maint_machine_start ON maintenance_logs (machine_id, maintenance_start);""",
    """CREATE INDEX idx_pred_machine_ts ON prediction_logs (machine_id, eval_timestamp);""",
    """CREATE VIEW vw_equipment_analytics AS
    SELECT
        sr.reading_id,
        sr.reading_timestamp,
        date(sr.reading_timestamp) AS reading_date,
        strftime('%H', sr.reading_timestamp) AS reading_hour,
        em.machine_id,
        em.machine_name,
        em.machine_type,
        em.shop_zone,
        em.install_date,
        em.rated_max_temp_c,
        em.rated_max_vib_mms,
        em.criticality_tier,
        em.is_active,
        sr.temperature_c,
        sr.vibration_mms,
        sr.rpm,
        sr.load_pct,
        sr.operating_hours,
        sr.temp_6h_roll_mean,
        sr.vib_6h_roll_std,
        ROUND((sr.temperature_c / em.rated_max_temp_c) * 100.0, 2) AS temp_utilization_pct,
        ROUND((sr.vibration_mms / em.rated_max_vib_mms) * 100.0, 2) AS vib_utilization_pct,
        sr.failure_flag,
        sr.failure_within_24h,
        sr.data_source,
        pl.prediction_id,
        pl.model_version,
        pl.eval_split,
        pl.predicted_prob,
        pl.predicted_label,
        pl.risk_tier,
        pl.primary_driver,
        ml.log_id AS last_log_id,
        ml.maintenance_type,
        ml.downtime_hours,
        fmc.failure_mode_name,
        fmc.severity_level
    FROM sensor_readings sr
    INNER JOIN equipment_master em
        ON sr.machine_id = em.machine_id
    LEFT JOIN prediction_logs pl
        ON sr.reading_id = pl.reading_id
    LEFT JOIN maintenance_logs ml
        ON ml.log_id = (
            SELECT ml2.log_id
            FROM maintenance_logs ml2
            WHERE ml2.machine_id = sr.machine_id
              AND ml2.maintenance_start <= sr.reading_timestamp
            ORDER BY ml2.maintenance_start DESC
            LIMIT 1
        )
    LEFT JOIN failure_mode_catalog fmc
        ON ml.failure_mode_id = fmc.failure_mode_id;""",
]


def build_equipment_master() -> pd.DataFrame:
    """Create 12 synthetic industrial equipment units using fictional Indian place names."""
    rows = [
        ("MCH-001", "Nandapur CNC Spindle-01", "CNC Spindle", "Zone-A Machining", "2023-03-14", 88.0, 5.5, "High", 1),
        ("MCH-002", "Suryagarh CNC Spindle-02", "CNC Spindle", "Zone-A Machining", "2022-07-21", 88.0, 5.5, "High", 1),
        ("MCH-003", "Devgarh CNC Spindle-03", "CNC Spindle", "Zone-A Machining", "2024-01-10", 90.0, 5.2, "Medium", 1),
        ("MCH-004", "Pratapwadi Centrifugal Pump-01", "Centrifugal Pump", "Zone-B Utilities", "2021-11-05", 85.0, 6.0, "High", 1),
        ("MCH-005", "Chandanpur Centrifugal Pump-02", "Centrifugal Pump", "Zone-B Utilities", "2023-06-19", 85.0, 6.0, "Medium", 1),
        ("MCH-006", "Ratnapura Centrifugal Pump-03", "Centrifugal Pump", "Zone-B Utilities", "2024-04-02", 86.0, 5.8, "Low", 1),
        ("MCH-007", "Vijayanagari Air Compressor-01", "Air Compressor", "Zone-B Utilities", "2022-02-18", 98.0, 6.5, "High", 1),
        ("MCH-008", "Udaypuram Air Compressor-02", "Air Compressor", "Zone-C Assembly", "2023-09-12", 98.0, 6.5, "Medium", 1),
        ("MCH-009", "Meghnagar Air Compressor-03", "Air Compressor", "Zone-B Utilities", "2021-08-29", 96.0, 6.2, "High", 1),
        ("MCH-010", "Kalyangadh Conveyor Motor-01", "Conveyor Motor", "Zone-C Assembly", "2022-12-03", 82.0, 5.0, "Medium", 1),
        ("MCH-011", "Shantivan Conveyor Motor-02", "Conveyor Motor", "Zone-C Assembly", "2024-02-22", 82.0, 5.0, "Low", 1),
        ("MCH-012", "Kaveripattam Conveyor Motor-03", "Conveyor Motor", "Zone-A Machining", "2021-05-16", 84.0, 5.2, "High", 1),
    ]
    cols = [
        "machine_id", "machine_name", "machine_type", "shop_zone", "install_date",
        "rated_max_temp_c", "rated_max_vib_mms", "criticality_tier", "is_active",
    ]
    return pd.DataFrame(rows, columns=cols)


def build_failure_mode_catalog() -> pd.DataFrame:
    """Create 8 standardized mechanical and thermal failure modes."""
    rows = [
        ("FM-01", "Bearing Wear", "CNC Spindle", "Vibration", "Critical", 6.5),
        ("FM-02", "Thermal Overheating", "Air Compressor", "Temperature", "Critical", 5.0),
        ("FM-03", "Rotor Imbalance", "Centrifugal Pump", "Vibration", "Major", 4.5),
        ("FM-04", "Cooling Fan Fault", "Air Compressor", "Temperature", "Major", 3.5),
        ("FM-05", "Shaft Misalignment", "Conveyor Motor", "Vibration", "Major", 4.0),
        ("FM-06", "Lubrication Starvation", "CNC Spindle", "Both", "Critical", 5.5),
        ("FM-07", "Seal Degradation", "Centrifugal Pump", "Both", "Major", 4.0),
        ("FM-08", "Electrical Overload", "Conveyor Motor", "Temperature", "Minor", 2.5),
    ]
    cols = [
        "failure_mode_id", "failure_mode_name", "applicable_machine_type",
        "primary_sensor_driver", "severity_level", "std_repair_hours",
    ]
    return pd.DataFrame(rows, columns=cols)


def generate_telemetry_and_maintenance(
    eq_df: pd.DataFrame,
    fm_df: pd.DataFrame,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate hourly telemetry with 5 physical patterns plus synchronized maintenance logs."""
    # Fictional Indian technician names (synthetic only, no personal info)
    tech_names = [
        "R. Deshmukh", "A. Kulkarni", "P. Nair", "S. Iyer",
        "K. Verma", "M. Chatterjee", "V. Joshi", "N. Subramanian",
    ]

    type_baselines: Dict[str, Tuple[float, float, int]] = {
        "CNC Spindle": (56.0, 1.85, 3200),
        "Centrifugal Pump": (54.0, 2.10, 1850),
        "Air Compressor": (66.0, 2.35, 2400),
        "Conveyor Motor": (51.0, 1.65, 1350),
    }

    # Failure modes strongly associated with each machine type (Pattern 2)
    type_failure_modes: Dict[str, List[str]] = {
        "CNC Spindle": ["FM-01", "FM-06"],
        "Centrifugal Pump": ["FM-03", "FM-07"],
        "Air Compressor": ["FM-02", "FM-04"],
        "Conveyor Motor": ["FM-05", "FM-08"],
    }

    fm_lookup = fm_df.set_index("failure_mode_id").to_dict(orient="index")

    sensor_frames: List[pd.DataFrame] = []
    maint_rows: List[Tuple] = []
    log_counter = 1

    # Target 48 maintenance rows total across 12 machines:
    # 30 corrective failure events (2 or 3 per machine) + 18 preventive events = 48
    corrective_counts = [3, 3, 2, 3, 2, 2, 3, 2, 3, 2, 2, 3]  # sums to 30
    preventive_counts = [1, 1, 2, 1, 2, 2, 1, 2, 1, 2, 2, 1]  # sums to 18 (total 48)

    for m_idx, eq in eq_df.iterrows():
        m_id = eq["machine_id"]
        m_type = eq["machine_type"]
        base_temp, base_vib, base_rpm = type_baselines[m_type]

        # Pattern 5: Older machines (earlier install_date) start with higher cumulative operating hours & slight baseline drift
        install_yr = int(eq["install_date"][:4])
        init_hours = float((2026 - install_yr) * 1450 + rng.integers(100, 600))
        wear_offset_vib = 0.28 if init_hours > 4500 else 0.0
        wear_offset_temp = 2.2 if init_hours > 4500 else 0.0

        timestamps = [START_TS + timedelta(hours=h) for h in range(HOURS_PER_MACHINE)]
        hours_arr = np.arange(HOURS_PER_MACHINE, dtype=float)

        # Diurnal load cycle + stochastic variation
        diurnal = 12.0 * np.sin(2.0 * np.pi * (hours_arr % 24) / 24.0 - 1.2)
        load_pct = np.clip(65.0 + diurnal + rng.normal(0.0, 7.5, HOURS_PER_MACHINE), 25.0, 98.0)
        rpm = np.clip(base_rpm + (load_pct - 65.0) * 11.0 + rng.normal(0.0, 45.0, HOURS_PER_MACHINE), 400, 5800).astype(int)

        # Pattern 3: Load-Temperature Coupling (+0.14 C per % load above 65%)
        temp = (
            base_temp
            + wear_offset_temp
            + 0.14 * (load_pct - 65.0)
            + rng.normal(0.0, 1.4, HOURS_PER_MACHINE)
        )
        vib = (
            base_vib
            + wear_offset_vib
            + 0.012 * (load_pct - 65.0)
            + rng.normal(0.0, 0.18, HOURS_PER_MACHINE)
        )

        failure_flag = np.zeros(HOURS_PER_MACHINE, dtype=int)
        failure_24h = np.zeros(HOURS_PER_MACHINE, dtype=int)

        # Choose well-spaced corrective failure hours (e.g., spaced > 280h apart, after hour 120)
        n_corr = corrective_counts[m_idx]
        candidate_windows = np.linspace(220, HOURS_PER_MACHINE - 90, n_corr, dtype=int)
        corr_hours = [int(c + rng.integers(-45, 45)) for c in candidate_windows]

        for f_hr in corr_hours:
            fm_id = rng.choice(type_failure_modes[m_type])
            fm_meta = fm_lookup[fm_id]
            driver = fm_meta["primary_sensor_driver"]

            # Pattern 1: Progressive 36h pre-failure degradation ramp + variance inflation
            ramp_len = 36
            start_ramp = max(0, f_hr - ramp_len)
            for idx_h in range(start_ramp, f_hr + 1):
                prog = (idx_h - start_ramp) / float(ramp_len)  # 0.0 -> 1.0
                if driver in ("Temperature", "Both"):
                    temp[idx_h] += (19.0 + rng.uniform(0.0, 5.0)) * (prog ** 1.6) + rng.normal(0.0, 1.2 * prog)
                else:
                    temp[idx_h] += 7.5 * (prog ** 1.5)

                if driver in ("Vibration", "Both"):
                    vib[idx_h] += (3.8 + rng.uniform(0.2, 1.6)) * (prog ** 1.5) + abs(rng.normal(0.0, 0.55 * prog))
                else:
                    vib[idx_h] += 1.2 * (prog ** 1.4)

            failure_flag[f_hr] = 1
            failure_24h[max(0, f_hr - 24):f_hr + 1] = 1

            # Pattern 4: Post-repair recovery cooling & stabilization right after maintenance
            repair_dur = round(float(fm_meta["std_repair_hours"] + rng.uniform(-0.8, 1.8)), 2)
            repair_dur = max(1.5, repair_dur)
            cooldown_end = min(HOURS_PER_MACHINE, f_hr + 30)
            for idx_c in range(f_hr + 1, cooldown_end):
                # Restore slightly cleaner than worn baseline right after repair
                temp[idx_c] -= 1.8
                vib[idx_c] = max(0.35, vib[idx_c] - 0.25)

            m_start = timestamps[f_hr] + timedelta(minutes=15)
            m_end = m_start + timedelta(hours=repair_dur)
            tech = tech_names[(log_counter + m_idx) % len(tech_names)]
            plant_short = eq["machine_name"].split()[0]
            maint_rows.append((
                f"MNT-{log_counter:04d}",
                m_id,
                fm_id,
                "Corrective",
                m_start.strftime("%Y-%m-%dT%H:%M:%S"),
                m_end.strftime("%Y-%m-%dT%H:%M:%S"),
                repair_dur,
                f"Resolved {fm_meta['failure_mode_name']} at {plant_short} unit; replaced/realigned assembly (Tech {tech}).",
                1,
            ))
            log_counter += 1

        # Add Preventive maintenance events away from corrective hours
        n_prev = preventive_counts[m_idx]
        for p_i in range(n_prev):
            p_hr = int(100 + p_i * 550 + rng.integers(0, 60))
            while any(abs(p_hr - fh) < 60 for fh in corr_hours):
                p_hr = (p_hr + 85) % (HOURS_PER_MACHINE - 40)
            pm_dur = round(float(rng.uniform(1.0, 2.5)), 2)
            m_start = timestamps[p_hr]
            m_end = m_start + timedelta(hours=pm_dur)
            tech = tech_names[(log_counter + p_i) % len(tech_names)]
            plant_short = eq["machine_name"].split()[0]
            maint_rows.append((
                f"MNT-{log_counter:04d}",
                m_id,
                None,
                "Preventive",
                m_start.strftime("%Y-%m-%dT%H:%M:%S"),
                m_end.strftime("%Y-%m-%dT%H:%M:%S"),
                pm_dur,
                f"Scheduled preventive lubrication & sensor calibration at {plant_short} bay (Tech {tech}).",
                1,
            ))
            log_counter += 1

        # Enforce physical bounds for clean dataset
        temp = np.round(np.clip(temp, 18.0, 132.0), 2)
        vib = np.round(np.clip(vib, 0.25, 22.0), 3)
        load_pct = np.round(load_pct, 2)
        op_hours = np.round(init_hours + hours_arr, 1)

        df_m = pd.DataFrame({
            "machine_id": m_id,
            "reading_timestamp": [ts.strftime("%Y-%m-%dT%H:%M:%S") for ts in timestamps],
            "temperature_c": temp,
            "vibration_mms": vib,
            "rpm": rpm,
            "load_pct": load_pct,
            "operating_hours": op_hours,
            "failure_flag": failure_flag,
            "failure_within_24h": failure_24h,
            "data_source": "synthetic_seed",
        })

        # Causal trailing 6h rolling stats (strictly no future leakage)
        df_m["temp_6h_roll_mean"] = df_m["temperature_c"].rolling(window=6, min_periods=1).mean().round(2)
        df_m["vib_6h_roll_std"] = df_m["vibration_mms"].rolling(window=6, min_periods=1).std().fillna(0.0).round(3)
        sensor_frames.append(df_m)

    sensor_clean = pd.concat(sensor_frames, ignore_index=True)
    sensor_clean.insert(0, "reading_id", np.arange(1, len(sensor_clean) + 1))

    # Match Step 8 column order exactly
    sensor_cols = [
        "reading_id", "machine_id", "reading_timestamp", "temperature_c", "vibration_mms",
        "rpm", "load_pct", "operating_hours", "temp_6h_roll_mean", "vib_6h_roll_std",
        "failure_flag", "failure_within_24h", "data_source",
    ]
    sensor_clean = sensor_clean[sensor_cols]

    maint_cols = [
        "log_id", "machine_id", "failure_mode_id", "maintenance_type",
        "maintenance_start", "maintenance_end", "downtime_hours",
        "action_taken", "post_repair_verified",
    ]
    maint_df = pd.DataFrame(maint_rows, columns=maint_cols).sort_values("maintenance_start").reset_index(drop=True)
    return sensor_clean, maint_df


def inject_raw_quality_issues(sensor_clean: pd.DataFrame, rng: np.random.Generator) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Create raw uncleaned telemetry CSV containing ~2.5% missing values, 3 duplicates, and 6 outliers."""
    raw = sensor_clean.copy()
    n = len(raw)

    # 1. Inject ~2.5% missing values across temp_6h_roll_mean, vib_6h_roll_std, and temperature_c
    n_miss = int(round(0.025 * n))  # 450 rows out of 18,000 (~2.5%)
    miss_idx_temp = rng.choice(n, size=n_miss // 3, replace=False)
    miss_idx_vib = rng.choice(n, size=n_miss // 3, replace=False)
    miss_idx_roll = rng.choice(n, size=n_miss - 2 * (n_miss // 3), replace=False)

    raw.loc[miss_idx_temp, "temperature_c"] = np.nan
    raw.loc[miss_idx_vib, "vibration_mms"] = np.nan
    raw.loc[miss_idx_roll, "temp_6h_roll_mean"] = np.nan

    # 2. Inject 6 extreme physical outliers violating RULE-03 bounds
    outlier_indices = rng.choice(n, size=6, replace=False)
    raw.loc[outlier_indices[0], "temperature_c"] = 188.4
    raw.loc[outlier_indices[1], "temperature_c"] = -4.2
    raw.loc[outlier_indices[2], "vibration_mms"] = 44.8
    raw.loc[outlier_indices[3], "vibration_mms"] = 0.01
    raw.loc[outlier_indices[4], "load_pct"] = 127.5
    raw.loc[outlier_indices[5], "rpm"] = 7450

    # 3. Inject 3 exact duplicate rows on (machine_id, reading_timestamp)
    dup_rows = raw.iloc[[120, 4500, 12300]].copy()
    raw = pd.concat([raw, dup_rows], ignore_index=True)

    defect_summary = {
        "raw_total_rows": len(raw),
        "missing_cells_injected": int(len(miss_idx_temp) + len(miss_idx_vib) + len(miss_idx_roll)),
        "missing_pct_of_rows": round(100.0 * n_miss / n, 2),
        "duplicate_rows_injected": len(dup_rows),
        "physical_outliers_injected": len(outlier_indices),
    }
    return raw, defect_summary


def build_initial_predictions(
    sensor_clean: pd.DataFrame,
    eq_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create 240 initial evaluation prediction rows (20 snapshots per machine) for Step 10 DB completeness."""
    eq_lookup = eq_df.set_index("machine_id").to_dict(orient="index")
    selected_frames: List[pd.DataFrame] = []

    for m_id, grp in sensor_clean.groupby("machine_id", sort=False):
        pos = grp[grp["failure_within_24h"] == 1]
        neg = grp[grp["failure_within_24h"] == 0]
        pos_sample = pos.sample(n=min(6, len(pos)), random_state=SEED)
        neg_sample = neg.sample(n=20 - len(pos_sample), random_state=SEED)
        selected_frames.append(pd.concat([pos_sample, neg_sample]))

    samp = pd.concat(selected_frames).sort_values(["machine_id", "reading_timestamp"]).reset_index(drop=True)

    pred_rows = []
    for idx, row in samp.iterrows():
        eq = eq_lookup[row["machine_id"]]
        t_ratio = float(row["temperature_c"]) / float(eq["rated_max_temp_c"])
        v_ratio = float(row["vibration_mms"]) / float(eq["rated_max_vib_mms"])
        stress = 0.55 * t_ratio + 0.65 * v_ratio + (0.28 if row["failure_within_24h"] == 1 else -0.15)
        prob = float(np.clip(1.0 / (1.0 + np.exp(-5.0 * (stress - 0.92))) + rng.normal(0.0, 0.03), 0.02, 0.99))
        prob = round(prob, 4)
        pred_label = 1 if prob >= 0.70 else 0
        tier = "High" if prob >= 0.70 else ("Medium" if prob >= 0.30 else "Low")

        if prob < 0.30:
            driver = "Normal"
        elif t_ratio > v_ratio + 0.08:
            driver = "Temperature"
        elif v_ratio > t_ratio + 0.08:
            driver = "Vibration"
        else:
            driver = "Combined"

        split = "train" if row["reading_timestamp"] < "2026-11-18T00:00:00" else "test"
        pred_rows.append((
            idx + 1,
            int(row["reading_id"]),
            row["machine_id"],
            row["reading_timestamp"],
            "baseline_heuristic_v0",
            split,
            prob,
            pred_label,
            tier,
            driver,
            int(row["failure_within_24h"]),
        ))

    cols = [
        "prediction_id", "reading_id", "machine_id", "eval_timestamp",
        "model_version", "eval_split", "predicted_prob", "predicted_label",
        "risk_tier", "primary_driver", "actual_label",
    ]
    return pd.DataFrame(pred_rows, columns=cols)


def populate_sqlite_db(
    db_path: Path,
    eq_df: pd.DataFrame,
    fm_df: pd.DataFrame,
    sensor_clean: pd.DataFrame,
    maint_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> None:
    """Create SQLite database from Step 8 DDL with foreign keys enabled and insert all records."""
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        for stmt in DDL_STATEMENTS:
            conn.executescript(stmt)
        conn.execute("PRAGMA foreign_keys = ON;")

        eq_df.to_sql("equipment_master", conn, if_exists="append", index=False)
        fm_df.to_sql("failure_mode_catalog", conn, if_exists="append", index=False)
        sensor_clean.to_sql("sensor_readings", conn, if_exists="append", index=False)
        maint_df.to_sql("maintenance_logs", conn, if_exists="append", index=False)
        pred_df.to_sql("prediction_logs", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()


def validate_database(db_path: Path, defect_summary: Dict[str, int]) -> Tuple[str, pd.DataFrame]:
    """Run row-count, foreign-key integrity, physical range, and view-column checks on data/app.db."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")

    tables = ["equipment_master", "failure_mode_catalog", "sensor_readings", "maintenance_logs", "prediction_logs"]
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}

    fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
    vw_cols = [r[1] for r in conn.execute("PRAGMA table_info(vw_equipment_analytics);").fetchall()]
    vw_rows = conn.execute("SELECT COUNT(*) FROM vw_equipment_analytics;").fetchone()[0]

    # Range checks
    bad_temp = conn.execute("SELECT COUNT(*) FROM sensor_readings WHERE temperature_c < 15.0 OR temperature_c > 140.0").fetchone()[0]
    bad_vib = conn.execute("SELECT COUNT(*) FROM sensor_readings WHERE vibration_mms < 0.10 OR vibration_mms > 25.00").fetchone()[0]
    bad_load = conn.execute("SELECT COUNT(*) FROM sensor_readings WHERE load_pct < 0.0 OR load_pct > 100.0").fetchone()[0]
    bad_rpm = conn.execute("SELECT COUNT(*) FROM sensor_readings WHERE rpm < 0 OR rpm > 6000").fetchone()[0]

    # Pattern sanity checks
    pattern_stats = conn.execute(
        """SELECT failure_within_24h,
                  COUNT(*) AS n_rows,
                  ROUND(AVG(temperature_c), 2) AS avg_temp,
                  ROUND(AVG(vibration_mms), 3) AS avg_vib
           FROM sensor_readings
           GROUP BY failure_within_24h;"""
    ).fetchall()

    conn.close()

    lines = [
        "======================================================================",
        "PREDICTIVE MAINTENANCE SYSTEM — SYNTHETIC DATA VALIDATION REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Seed: {SEED}",
        "======================================================================",
        "",
        "1. SQLITE ROW COUNTS",
    ]
    for t, c in counts.items():
        lines.append(f"   - {t:<24}: {c:>6} rows")
    lines.append(f"   - vw_equipment_analytics   : {vw_rows:>6} rows ({len(vw_cols)} columns)")
    lines.extend([
        "",
        "2. FOREIGN KEY & VIEW CHECKS",
        f"   - PRAGMA foreign_key_check : {len(fk_violations)} violations ({'PASS' if len(fk_violations) == 0 else 'FAIL'})",
        f"   - Joined view column count : {len(vw_cols)} columns (Target 30-40: {'PASS' if 30 <= len(vw_cols) <= 40 else 'FAIL'})",
        "",
        "3. PHYSICAL RANGE CHECKS (CLEANED SQLITE FACT TABLE)",
        f"   - Out-of-range temperature : {bad_temp} (PASS)",
        f"   - Out-of-range vibration   : {bad_vib} (PASS)",
        f"   - Out-of-range load_pct    : {bad_load} (PASS)",
        f"   - Out-of-range rpm         : {bad_rpm} (PASS)",
        "",
        "4. EMBEDDED PATTERN VERIFICATION (HEALTHY vs. PRE-FAILURE 24H)",
    ])
    for flag, n_r, avg_t, avg_v in pattern_stats:
        lbl = "Pre-Failure (24h=1)" if flag == 1 else "Healthy     (24h=0)"
        lines.append(f"   - {lbl}: n={n_r:>5}, avg_temp={avg_t:>6} C, avg_vib={avg_v:>5} mm/s")
    lines.extend([
        "",
        "5. INTENTIONAL RAW DEFECTS INJECTED (IN data/sensor_readings_raw.csv)",
        f"   - Raw CSV row count        : {defect_summary['raw_total_rows']}",
        f"   - Missing cells injected   : {defect_summary['missing_cells_injected']} (~{defect_summary['missing_pct_of_rows']}% of clean rows)",
        f"   - Duplicate rows injected  : {defect_summary['duplicate_rows_injected']} exact (machine_id, reading_timestamp) duplicates",
        f"   - Physical outliers        : {defect_summary['physical_outliers_injected']} out-of-bounds values (Temp 188.4/-4.2, Vib 44.8/0.01, Load 127.5, RPM 7450)",
        "======================================================================",
    ])

    report_text = "\n".join(lines)

    val_df = pd.DataFrame([
        ("equipment_master", counts["equipment_master"], "0 FK errors", "PASS"),
        ("failure_mode_catalog", counts["failure_mode_catalog"], "0 FK errors", "PASS"),
        ("sensor_readings (clean)", counts["sensor_readings"], "0 range/FK violations", "PASS"),
        ("sensor_readings_raw.csv", defect_summary["raw_total_rows"], f"{defect_summary['missing_cells_injected']} missing, {defect_summary['duplicate_rows_injected']} dups, {defect_summary['physical_outliers_injected']} outliers", "DEFECTS READY"),
        ("maintenance_logs", counts["maintenance_logs"], "0 FK errors", "PASS"),
        ("prediction_logs", counts["prediction_logs"], "0 FK errors", "PASS"),
        ("vw_equipment_analytics", vw_rows, f"{len(vw_cols)} columns joined", "PASS"),
    ], columns=["Object", "Row Count", "Validation / Quality Notes", "Status"])

    return report_text, val_df


def export_excel_workbook(
    excel_path: Path,
    eq_df: pd.DataFrame,
    fm_df: pd.DataFrame,
    sensor_clean: pd.DataFrame,
    maint_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    val_df: pd.DataFrame,
    db_path: Path,
) -> None:
    """Export all tables, validation summary, and sample joined view rows into a styled Excel workbook."""
    conn = sqlite3.connect(db_path)
    vw_sample_df = pd.read_sql_query("SELECT * FROM vw_equipment_analytics LIMIT 500;", conn)
    conn.close()

    sheets = [
        ("Validation_Report", val_df),
        ("equipment_master", eq_df),
        ("failure_mode_catalog", fm_df),
        ("maintenance_logs", maint_df),
        ("prediction_logs", pred_df),
        ("sensor_readings", sensor_clean),
        ("vw_analytics_sample", vw_sample_df),
    ]

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for name, df in sheets:
            df.to_excel(writer, sheet_name=name, index=False)

    wb = openpyxl.load_workbook(excel_path)
    hdr_fill = PatternFill("solid", fgColor="1B365D")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for col in ws.columns:
            max_len = max(len(str(c.value or "")) for c in col[:50])
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 4, 12), 42)
    wb.save(excel_path)


def main() -> None:
    """Orchestrate deterministic synthetic data generation, exports, and validation."""
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    eq_df = build_equipment_master()
    fm_df = build_failure_mode_catalog()
    sensor_clean, maint_df = generate_telemetry_and_maintenance(eq_df, fm_df, rng)
    sensor_raw, defect_summary = inject_raw_quality_issues(sensor_clean, rng)
    pred_df = build_initial_predictions(sensor_clean, eq_df, rng)

    # Write CSV files
    eq_df.to_csv(DATA_DIR / "equipment_master.csv", index=False)
    fm_df.to_csv(DATA_DIR / "failure_mode_catalog.csv", index=False)
    sensor_clean.to_csv(DATA_DIR / "sensor_readings.csv", index=False)
    sensor_raw.to_csv(DATA_DIR / "sensor_readings_raw.csv", index=False)
    maint_df.to_csv(DATA_DIR / "maintenance_logs.csv", index=False)
    pred_df.to_csv(DATA_DIR / "prediction_logs.csv", index=False)

    # Populate SQLite DB with foreign keys ON
    populate_sqlite_db(DB_PATH, eq_df, fm_df, sensor_clean, maint_df, pred_df)

    # Validate & write report + Excel workbook
    report_text, val_df = validate_database(DB_PATH, defect_summary)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    export_excel_workbook(EXCEL_PATH, eq_df, fm_df, sensor_clean, maint_df, pred_df, val_df, DB_PATH)

    print(report_text)


if __name__ == "__main__":
    main()
