"""
Supervised ML failure forecasting pipeline, evaluation metrics, What-If & batch scoring.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.db import DB_PATH, PROJECT_ROOT, query_df
from src.features import ML_FEATURE_COLS, engineer_rolling_features

MODEL_PATH = PROJECT_ROOT / "models" / "failure_model.joblib"

CATEGORY_RATED_LIMITS: Dict[str, Dict[str, float]] = {
    "CNC Spindle": {"rated_max_temp_c": 88.0, "rated_max_vib_mms": 5.5},
    "Centrifugal Pump": {"rated_max_temp_c": 85.0, "rated_max_vib_mms": 6.0},
    "Air Compressor": {"rated_max_temp_c": 98.0, "rated_max_vib_mms": 6.5},
    "Conveyor Motor": {"rated_max_temp_c": 82.0, "rated_max_vib_mms": 5.0},
}


def classify_risk_tier(prob: float) -> str:
    """Classify predicted probability into RULE-01 risk tiers."""
    if prob >= 0.70:
        return "High"
    if prob >= 0.30:
        return "Medium"
    return "Low"


def determine_primary_driver(
    temperature_c: float,
    vibration_mms: float,
    rated_max_temp_c: float,
    rated_max_vib_mms: float,
    prob: float,
) -> str:
    """Identify the dominant anomalous sensor channel driving risk."""
    if prob < 0.30:
        return "Normal"
    t_ratio = float(temperature_c) / max(float(rated_max_temp_c), 1e-6)
    v_ratio = float(vibration_mms) / max(float(rated_max_vib_mms), 1e-6)
    if t_ratio > v_ratio + 0.08:
        return "Temperature"
    if v_ratio > t_ratio + 0.08:
        return "Vibration"
    return "Combined"


def _compute_metrics_dict(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def train_and_save_model(model_path: Optional[Path] = None, update_db: bool = True) -> Dict[str, Any]:
    """
    Train Logistic Regression (baseline) and Random Forest (champion) chronologically,
    persist `models/failure_model.joblib`, and refresh `prediction_logs` in SQLite.
    """
    target_path = Path(model_path) if model_path else MODEL_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    df = query_df(
        """
        SELECT sr.*, em.machine_type, em.rated_max_temp_c, em.rated_max_vib_mms
        FROM sensor_readings sr
        INNER JOIN equipment_master em ON sr.machine_id = em.machine_id
        ORDER BY sr.reading_timestamp, sr.machine_id;
        """
    )
    feat_df = engineer_rolling_features(df)
    feat_df = feat_df.sort_values(["reading_timestamp", "machine_id"]).reset_index(drop=True)

    # Strict chronological 80/20 split to avoid time-series leakage
    feat_df["reading_timestamp"] = pd.to_datetime(
    feat_df["reading_timestamp"],
    errors="coerce"
)
    split_ts = feat_df["reading_timestamp"].quantile(0.80) if hasattr(feat_df["reading_timestamp"], "quantile") else None
    unique_ts = sorted(feat_df["reading_timestamp"].unique())
    cutoff_ts = unique_ts[int(len(unique_ts) * 0.80)]

    train_df = feat_df[feat_df["reading_timestamp"] < cutoff_ts].copy()
    test_df = feat_df[feat_df["reading_timestamp"] >= cutoff_ts].copy()

    X_train = train_df[ML_FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_df["failure_within_24h"].to_numpy(dtype=int)
    X_test = test_df[ML_FEATURE_COLS].to_numpy(dtype=float)
    y_test = test_df["failure_within_24h"].to_numpy(dtype=int)

    # Model 1: Baseline Logistic Regression
    logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    logreg.fit(X_train, y_train)
    logreg_prob = logreg.predict_proba(X_test)[:, 1]
    logreg_fpr, logreg_tpr, _ = roc_curve(y_test, logreg_prob)

    # Model 2: Champion Random Forest Classifier
    rf = RandomForestClassifier(
        n_estimators=180,
        max_depth=10,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

    importances = (
        pd.DataFrame({"feature": ML_FEATURE_COLS, "importance": rf.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    bundle: Dict[str, Any] = {
        "model_version": "rf_v1.0",
        "model": rf,
        "baseline_model": logreg,
        "feature_cols": ML_FEATURE_COLS,
        "cutoff_timestamp": cutoff_ts,
        "y_test": y_test,
        "y_prob_rf": rf_prob,
        "y_prob_logreg": logreg_prob,
        "roc_rf": {"fpr": rf_fpr.tolist(), "tpr": rf_tpr.tolist()},
        "roc_logreg": {"fpr": logreg_fpr.tolist(), "tpr": logreg_tpr.tolist()},
        "comparison": [
            {"model": "Logistic Regression (Baseline)", **_compute_metrics_dict(y_test, logreg_prob, 0.50)},
            {"model": "Random Forest (rf_v1.0)", **_compute_metrics_dict(y_test, rf_prob, 0.50)},
        ],
        "feature_importance": importances.to_dict(orient="records"),
    }
    joblib.dump(bundle, target_path)

    if update_db:
        _refresh_prediction_logs(feat_df, rf, cutoff_ts)

    return bundle


def _refresh_prediction_logs(feat_df: pd.DataFrame, model: RandomForestClassifier, cutoff_ts: str) -> None:
    """Populate 240 ML-scored snapshots in `prediction_logs` including latest tick per machine."""
    all_probs = model.predict_proba(feat_df[ML_FEATURE_COLS].to_numpy(dtype=float))[:, 1]
    scored = feat_df.copy()
    scored["predicted_prob"] = np.round(all_probs, 4)

    selected_parts: List[pd.DataFrame] = []
    for m_id, grp in scored.groupby("machine_id", sort=False):
        latest = grp.tail(1)
        rest = grp.iloc[:-1]
        pos = rest[rest["failure_within_24h"] == 1]
        neg = rest[rest["failure_within_24h"] == 0]
        pos_s = pos.sample(n=min(6, len(pos)), random_state=42)
        neg_s = neg.sample(n=19 - len(pos_s), random_state=42)
        selected_parts.append(pd.concat([latest, pos_s, neg_s]))

    samp = pd.concat(selected_parts).sort_values(["machine_id", "reading_timestamp"]).reset_index(drop=True)

    rows = []
    for idx, row in samp.iterrows():
        prob = float(row["predicted_prob"])
        pred_lbl = 1 if prob >= 0.50 else 0
        tier = classify_risk_tier(prob)
        driver = determine_primary_driver(
            row["temperature_c"],
            row["vibration_mms"],
            row["rated_max_temp_c"],
            row["rated_max_vib_mms"],
            prob,
        )
        split = "train" if row["reading_timestamp"] < cutoff_ts else "test"
        rows.append((
            idx + 1,
            int(row["reading_id"]),
            row["machine_id"],
            row["reading_timestamp"],
            "rf_v1.0",
            split,
            prob,
            pred_lbl,
            tier,
            driver,
            int(row["failure_within_24h"]),
        ))

    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("DELETE FROM prediction_logs;")
        conn.executemany(
            """
            INSERT INTO prediction_logs (
                prediction_id, reading_id, machine_id, eval_timestamp, model_version,
                eval_split, predicted_prob, predicted_label, risk_tier, primary_driver, actual_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> Dict[str, Any]:
    """Load persisted ML pipeline bundle from disk (training automatically if absent)."""
    if not MODEL_PATH.exists():
        return train_and_save_model(MODEL_PATH, update_db=False)
    return joblib.load(MODEL_PATH)


def evaluate_holdout_metrics(bundle: Dict[str, Any], threshold: float = 0.50, model_key: str = "rf") -> Dict[str, Any]:
    """Compute Recall, Precision, F1, ROC-AUC, and confusion counts at the given threshold."""
    y_true = np.asarray(bundle["y_test"], dtype=int)
    prob_key = "y_prob_rf" if model_key == "rf" else "y_prob_logreg"
    y_prob = np.asarray(bundle[prob_key], dtype=float)
    return _compute_metrics_dict(y_true, y_prob, threshold)


def predict_single_scenario(
    bundle: Dict[str, Any],
    machine_type: str,
    temperature_c: float,
    vibration_mms: float,
    rpm: int,
    load_pct: float,
    operating_hours: float,
) -> Dict[str, Any]:
    """Run deterministic What-If risk prediction for user-supplied operating parameters."""
    limits = CATEGORY_RATED_LIMITS.get(machine_type, {"rated_max_temp_c": 90.0, "rated_max_vib_mms": 5.5})
    r_temp = limits["rated_max_temp_c"]
    r_vib = limits["rated_max_vib_mms"]

    temp_util = (float(temperature_c) / r_temp) * 100.0
    vib_util = (float(vibration_mms) / r_vib) * 100.0
    # Approximate short-term ramp signals when single snapshot is entered interactively
    est_temp_delta = max(0.0, float(temperature_c) - (0.68 * r_temp)) * 0.25
    est_vib_delta = max(0.0, float(vibration_mms) - (0.38 * r_vib)) * 0.30
    est_vib_std = max(0.12, 0.14 * float(vibration_mms))

    row = pd.DataFrame([{
        "temperature_c": float(temperature_c),
        "vibration_mms": float(vibration_mms),
        "rpm": int(rpm),
        "load_pct": float(load_pct),
        "operating_hours": float(operating_hours),
        "temp_6h_roll_mean": float(temperature_c) - est_temp_delta * 0.5,
        "vib_6h_roll_std": est_vib_std,
        "temp_12h_roll_mean": float(temperature_c) - est_temp_delta * 0.8,
        "vib_12h_roll_mean": max(0.25, float(vibration_mms) - est_vib_delta * 0.8),
        "temp_6h_delta": est_temp_delta,
        "vib_6h_delta": est_vib_delta,
        "temp_utilization_pct": temp_util,
        "vib_utilization_pct": vib_util,
    }])

    prob = float(bundle["model"].predict_proba(row[bundle["feature_cols"]].to_numpy(dtype=float))[:, 1][0])
    prob = round(float(np.clip(prob, 0.0, 1.0)), 4)
    tier = classify_risk_tier(prob)
    driver = determine_primary_driver(temperature_c, vibration_mms, r_temp, r_vib, prob)
    return {
        "predicted_prob": prob,
        "risk_tier": tier,
        "primary_driver": driver,
        "temp_utilization_pct": round(temp_util, 2),
        "vib_utilization_pct": round(vib_util, 2),
    }


def score_batch_dataframe(bundle: Dict[str, Any], batch_df: pd.DataFrame, eq_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Score a validated batch sensor DataFrame and attach probability, tier, and primary driver."""
    work = batch_df.copy()
    if eq_df is not None and not eq_df.empty and "rated_max_temp_c" not in work.columns:
        eq_cols = eq_df[["machine_id", "rated_max_temp_c", "rated_max_vib_mms"]].drop_duplicates()
        work = work.merge(eq_cols, on="machine_id", how="left")
    if "rated_max_temp_c" not in work.columns:
        work["rated_max_temp_c"] = 90.0
    else:
        work["rated_max_temp_c"] = work["rated_max_temp_c"].fillna(90.0)
    if "rated_max_vib_mms" not in work.columns:
        work["rated_max_vib_mms"] = 5.5
    else:
        work["rated_max_vib_mms"] = work["rated_max_vib_mms"].fillna(5.5)

    feat_df = engineer_rolling_features(work)
    probs = bundle["model"].predict_proba(feat_df[bundle["feature_cols"]].to_numpy(dtype=float))[:, 1]
    feat_df["predicted_prob"] = np.round(probs, 4)
    feat_df["risk_tier"] = [classify_risk_tier(p) for p in feat_df["predicted_prob"]]
    feat_df["primary_driver"] = [
        determine_primary_driver(r.temperature_c, r.vibration_mms, r.rated_max_temp_c, r.rated_max_vib_mms, r.predicted_prob)
        for r in feat_df.itertuples()
    ]
    return feat_df


if __name__ == "__main__":
    out_bundle = train_and_save_model(update_db=True)
    print("Trained & saved ML bundle:", MODEL_PATH)
    for row in out_bundle["comparison"]:
        print(row)
