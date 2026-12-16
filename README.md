<<<<<<< HEAD
# Predictive Maintenance and Failure Forecasting System

> **Author:** Armeen Kafeel (Roll No: `2500320140032`) · **Program:** MCA 2nd Year (Data Analytics), ABES Engineering College  
> **Mentor:** Dinesh Sereno  
> **Live App (Streamlit Community Cloud):** `[https://mini-project-vx7wfp22vae699dztbve8v.streamlit.app/](https://mini-project-vx7wfp22vae699dztbve8v.streamlit.app/)

---

## Overview
An end-to-end **Data Analytics & Predictive Maintenance** web application built with **Python, SQLite, pandas, NumPy, SciPy/statsmodels, scikit-learn, Plotly, and Tailwind-styled Streamlit**. It transforms hourly equipment sensor telemetry (temperature in °C, RMS vibration in mm/s, RPM, load %, and operating hours) into **24–48 hour failure risk forecasts**, statistical significance proofs, and interactive maintenance triage.

**Data Policy:** 100% synthetic seeded telemetry (`seed = 42`) using fictional Indian industrial plant names. Zero real personal or proprietary plant data is used.

---

## Key Capabilities & Operational Questions Covered (`OQ-01`–`OQ-10`)
- **Home & Fleet Health Triage (`UI-01`, `UI-02`):** 24–48h failure risk ranking, configurable alert cutoff slider (`0.30–0.90`), zone/category health breakdowns, and CSV handover export (`OQ-01`, `OQ-02`).
- **Sensor Trends, EDA & Hypothesis Testing (`UI-03`):** Pre-failure trajectory plots with 6h causal rolling overlays and failure markers, healthy vs. failing descriptive statistics (`Mean`, `Median`, `SD`, `IQR`, `P95`), Pearson/Spearman correlation heatmaps, and Welch *t*-test / Mann–Whitney *U* significance checks (`OQ-03`–`OQ-06`).
- **ML Failure Forecasting (`UI-04`):** Chronological holdout comparison (`Logistic Regression` baseline vs. `Random Forest`), ROC curves, live threshold-tuned Confusion Matrix, and feature importance (`OQ-05`, `OQ-08`).
- **What-If Simulator & Batch CSV Scoring (`UI-05`):** Interactive sensor risk gauge and `RULE-08`-validated CSV batch upload + download (`OQ-09`, `BR-13`).
- **Maintenance Pareto & Data Quality Audit (`UI-06`):** Failure mode Pareto analysis, 24h pre/post repair sensor stability deltas, and raw CSV (`18,003` rows with injected defects) vs. cleaned SQLite (`18,000` rows, `0` violations) audit (`OQ-07`, `OQ-10`).

---

## Repository Structure

```text
├── app.py                              # Entry point (UI-01)
├── pages/                              # Multipage Streamlit views (UI-02..UI-06)
├── src/                                # DB, data loader, features, statistics, ML, UI & generator
├── data/                               # SQLite data/app.db, CSVs, Excel export & validation report
├── models/                             # Persisted failure_model.joblib (auto-trains if absent)
├── tests/                              # pytest + Streamlit AppTest suites (TC-T-01..18)
├── docs/                               # Full 18-step SDLC Word & Excel artifacts
├── .streamlit/config.toml              # Light industrial theme (#1B365D)
├── requirements.txt                    # Dependencies for local & Streamlit Cloud
├── runtime.txt                         # python-3.12 pin
└── BUILD_PLAN.md                       # Step-by-step build specification
```

---

## Local Setup & Execution

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and persist ML model + refresh prediction_logs (recommended before first launch)
python -m src.ml_model

# 4. Run full automated pytest + Streamlit AppTest suite
pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

---

## Streamlit Community Cloud Deployment
1. Push repository (`main` branch) to GitHub as `2500320140032-predictive-maintenance`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app**.
3. Select repository, branch `main`, main file `app.py`, and desired URL (`2500320140032-predictive-maintenance`).
4. Click **Deploy** and monitor build logs (`2–5` minutes).
=======
# Mini-project
>>>>>>> 1ad6ea7d9461616f3aa0aab6657e75b1bc74c30b
