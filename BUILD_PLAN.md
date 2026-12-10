# BUILD PLAN — Predictive Maintenance and Failure Forecasting System

> **Author:** Armeen Kafeel (Roll No: `2500320140032`, MCA 2nd Year DA, ABES Engineering College)  
> **Mentor:** Dinesh Sereno  
> **Step:** 14 — Master AI & Developer Execution Plan (Executed task-by-task in Step 15 & Deployed in Step 16)

---

## 1. Project Summary (10 Lines) & Document Links

1. **Goal:** Build an end-to-end Predictive Maintenance and Failure Forecasting System converting equipment temperature and vibration telemetry into 24–48 hour failure risk forecasts.
2. **Domain & Users:** Tailored for Plant Managers (`SH-01`), Maintenance Engineers (`SH-02`), Reliability Analysts (`SH-03`), and Workshop Technicians (`SH-04`).
3. **Core Questions:** Answers 10 verified Operational Questions (`OQ-01`–`OQ-10`) spanning risk triage, fleet distribution, pre-failure trajectories, statistics, ML metrics, What-If, and repair impact.
4. **Requirements:** Implements 13 Business Requirements (`BR-01`–`BR-13`; 8 `Must`, 3 `Should`, 2 `Could`) and 8 Business Rules (`RULE-01`–`RULE-08`), omitting Step 6 PRD in favor of 15 TRD Functional Requirements (`FR-01`–`FR-15`).
5. **Database:** Persists 5 normalized SQLite tables (`equipment_master`, `failure_mode_catalog`, `sensor_readings`, `maintenance_logs`, `prediction_logs`) plus a 37-column view (`vw_equipment_analytics`) in `data/app.db`.
6. **Synthetic Data:** Generated deterministically (`seed=42`) using fictional Indian industrial plant names, 5 embedded physical degradation patterns, and 18,000 clean hourly telemetry rows alongside 18,003 raw defective rows (`sensor_readings_raw.csv`).
7. **Analytics & ML:** Combines causal 6h rolling features, descriptive statistics, Pearson/Spearman correlations, Welch's *t*-test / Mann–Whitney *U* tests (`p < 0.05`), and supervised ML models targeting `Recall >= 0.85` and `ROC-AUC >= 0.85`.
8. **User Stories & UI:** Delivers 16 Agile User Stories (`US-01`–`US-16`, 55 points) across 6 multipage Streamlit screens (`UI-01`–`UI-06`) styled with Tailwind CDN via `st.iframe` and interactive Plotly charts.
9. **Quality Assurance:** Enforces 16 Functional (`TC-F-01`–`TC-F-16`) and 18 Technical (`TC-T-01`–`TC-T-18`) test cases using `pytest` and `streamlit.testing.v1.AppTest` (`< 3.0s` render target).
10. **Deployment:** Ships via GitHub to Streamlit Community Cloud with `README.md`, pinned `requirements.txt`, and complete ABES academic documentation.

### Project Document Index

| Step | Document / Artifact | Path |
|---|---|---|
| Step 1 | Project Understanding & Scoping | [docs/01_Armeen_project_understanding.docx](docs/01_Armeen_project_understanding.docx) |
| Step 2 | How Might We (HMW) Framing | [docs/02_HMW_Statements.docx](docs/02_HMW_Statements.docx) |
| Step 3 | Business Needs Analysis | [docs/03_Needs_Analysis.docx](docs/03_Needs_Analysis.docx) |
| Step 4/8/11/12/13 | Final Requirements Traceability Matrix | [docs/04_Traceability_Matrix.xlsx](docs/04_Traceability_Matrix.xlsx) |
| Step 5 | Business Requirements Document (BRD) | [docs/05_BRD.docx](docs/05_BRD.docx) |
| Step 7 | Technical Requirements Document (TRD) | [docs/07_TRD.docx](docs/07_TRD.docx) |
| Step 8 | SQLite Database Design & DDL | [docs/08_Database_Design.xlsx](docs/08_Database_Design.xlsx) |
| Step 9 | Crow's-Foot ER Diagram & Review | [docs/09_ER_Diagram.docx](docs/09_ER_Diagram.docx) · [PNG](docs/09_ER_Diagram.png) |
| Step 10 | Synthetic Dataset & Validation Report | [docs/10_Dataset_Generation.docx](docs/10_Dataset_Generation.docx) · [src/generate_data.py](src/generate_data.py) · [data/app.db](data/app.db) |
| Step 11 | Agile User Stories & Sprint Plan | [docs/11_User_Stories.docx](docs/11_User_Stories.docx) |
| Step 12 | UI Framework, Wireframes & Starter UI | [docs/12_UI_Framework.docx](docs/12_UI_Framework.docx) · [src/ui.py](src/ui.py) · [.streamlit/config.toml](.streamlit/config.toml) |
| Step 13 | QA Test Cases & Automated Suites | [docs/13_Test_Cases.docx](docs/13_Test_Cases.docx) · [tests/](tests/) |

---

## 2. Final Folder Structure

```text
Mini project/
├── app.py                                  # UI-01: Landing Overview KPIs & About
├── BUILD_PLAN.md                           # Step 14 Master Build Plan (this file)
├── README.md                               # Step 16 Project documentation & live URL
├── requirements.txt                        # Pinned Python 3.12+ dependencies
├── runtime.txt                             # python-3.12 pin for Streamlit Community Cloud
├── .streamlit/
│   └── config.toml                         # Corporate light industrial theme (#1B365D)
├── data/
│   ├── app.db                              # Normalized SQLite DB (5 tables + 37-col view)
│   ├── predictive_maintenance_data.xlsx    # Multi-sheet synthetic export + validation
│   ├── equipment_master.csv                # 12 synthetic Indian plant assets
│   ├── failure_mode_catalog.csv            # 8 standardized failure modes
│   ├── sensor_readings.csv                 # 18,000 cleaned hourly sensor readings
│   ├── sensor_readings_raw.csv             # 18,003 raw defective rows for cleaning audit
│   ├── maintenance_logs.csv                # 48 repair/preventive work orders
│   ├── prediction_logs.csv                 # 240 scored evaluation snapshots
│   └── validation_report.txt               # Automated schema, FK & range audit log
├── models/
│   └── failure_model.joblib                # Persisted sklearn pipeline + holdout eval bundle
├── pages/
│   ├── 1_Fleet_Health_Overview.py          # UI-02: Risk ranking, alerts & CSV export
│   ├── 2_Sensor_EDA_and_Stats.py           # UI-03: Trajectories, boxplots, corr & Welch/MWU
│   ├── 3_Failure_Forecasting_ML.py         # UI-04: Model compare, ROC, CM & threshold tuning
│   ├── 4_What_If_and_Batch_Scoring.py      # UI-05: Interactive What-If gauge & batch CSV scorer
│   └── 5_Maintenance_and_Data_Audit.py     # UI-06: Failure mode Pareto, pre/post & DQ audit
├── src/
│   ├── __init__.py
│   ├── generate_data.py                    # Step 10 deterministic generator (seed=42)
│   ├── db.py                               # Read-only/WAL SQLite helper & parameterized queries
│   ├── data_loader.py                      # @st.cache_data loaders, cleaning & RULE-08 CSV guard
│   ├── features.py                         # Causal rolling mean/std/rate-of-change transforms
│   ├── statistics.py                       # Descriptive stats, correlations, Welch/MWU, Pareto
│   ├── ml_model.py                         # Train/eval/persist RF & LogReg + What-If/batch scoring
│   └── ui.py                               # Tailwind st.iframe header/KPIs + Plotly theme + sidebar
├── tests/
│   ├── test_data.py                        # TC-T-01..06 (DB, FKs, cleaning, RULE-08)
│   ├── test_analysis.py                    # TC-T-07..14 (rolling, KPIs, stats, ML Recall/What-If)
│   └── test_app.py                         # TC-T-15..18 (AppTest multipage & <3s load)
└── docs/                                   # Steps 1..18 Word & Excel deliverables
```

---

## 3. Sequential Build Tasks (`BUILD-01` to `BUILD-12`)

### `BUILD-01` — Environment Setup, `requirements.txt` & Runtime Config
- **Goal:** Pin all dependencies, configure Python runtime for Streamlit Community Cloud, and install missing local packages (`plotly`, `scikit-learn`, `scipy`, `statsmodels`, `pytest`).
- **Files:** `requirements.txt`, `runtime.txt`, `.streamlit/config.toml`
- **User Stories + Feature IDs:** Foundation for `US-01`, `US-16` | `TRD Sec 8 & 9` (`BR-12`)
- **Exact Prompt for the AI:**
  > "Create `requirements.txt` with pinned versions for streamlit, pandas, numpy, scipy, statsmodels, scikit-learn, joblib, plotly, openpyxl, and pytest, and create `runtime.txt` pinning `python-3.12`. Verify `.streamlit/config.toml` matches the #1B365D theme and install all packages locally so `pytest`, `plotly`, `scipy`, `statsmodels`, and `scikit-learn` import without error."
- **How to Check It:** Run `python -c "import streamlit, pandas, numpy, scipy, statsmodels, sklearn, joblib, plotly, pytest; print('ALL OK')"` and verify `.streamlit/config.toml` exists.
- **Tests That Must Pass:** Prerequisite for `TC-T-01`–`TC-T-18`.

---

### `BUILD-02` — Database Connection, Cached Data Loader & Cleaning Pipeline
- **Goal:** Implement read-only/WAL SQLite connection utilities, `@st.cache_data(ttl=300)` table/view loaders, raw sensor cleaning (`clean_sensor_dataframe`), and batch CSV schema validation (`validate_batch_csv` per `RULE-08`).
- **Files:** `src/db.py`, `src/data_loader.py`
- **User Stories + Feature IDs:** `US-01`, `US-02`, `US-15` | `FR-12`, `FR-13`, `FR-14` (`BR-12`, `BR-13`)
- **Exact Prompt for the AI:**
  > "Implement `src/db.py` resolving `data/app.db` relative to repo root with parameterized `query_df()` and `PRAGMA foreign_keys = ON`. Implement `src/data_loader.py` with `@st.cache_data(ttl=300)` loaders (`load_equipment_master`, `load_failure_modes`, `load_sensor_readings`, `load_maintenance_logs`, `load_prediction_logs`, `load_analytics_view`, `load_raw_sensor_csv`), plus `clean_sensor_dataframe(raw_df)` (deduplicate `(machine_id, reading_timestamp)`, enforce `RULE-03` bounds, impute missing values) returning `(cleaned_df, audit_dict)`, and `validate_batch_csv(df)` returning `(bool, message)`."
- **How to Check It:** Execute `pytest tests/test_data.py -v` and confirm all 6 data tests pass.
- **Tests That Must Pass:** `TC-T-01`, `TC-T-02`, `TC-T-03`, `TC-T-04`, `TC-T-05`, `TC-T-06`.

---

### `BUILD-03` — Causal Feature Engineering & Statistical Analysis Engine
- **Goal:** Build leak-free causal rolling transforms and all statistical computation helpers (KPI utilization %, fleet health summary, descriptive stats, correlations, Welch's *t*-test + Mann–Whitney *U*, Pareto, pre/post repair deltas).
- **Files:** `src/features.py`, `src/statistics.py`
- **User Stories + Feature IDs:** `US-03`, `US-08`, `US-09`, `US-10`, `US-13`, `US-14` | `FR-05`, `FR-06`, `FR-07`, `FR-08`, `FR-11` (`BR-05`–`BR-08`, `BR-11`)
- **Exact Prompt for the AI:**
  > "Implement `src/features.py` with `engineer_rolling_features(df)` computing causal trailing 6h/12h/24h rolling mean/std and deltas grouped strictly by `machine_id` sorted by `reading_timestamp`. Implement `src/statistics.py` with `compute_utilization_kpis`, `summarize_fleet_health`, `compute_failure_mode_pareto`, `compute_grouped_descriptive_stats`, `compute_correlation_matrix`, `run_hypothesis_tests` (Welch's t-test + Mann-Whitney U + Cohen's d), and `compute_pre_post_maintenance_delta`."
- **How to Check It:** Run `pytest tests/test_analysis.py -k "tc_t_07 or tc_t_08 or tc_t_09 or tc_t_11 or tc_t_12" -v`.
- **Tests That Must Pass:** `TC-T-07`, `TC-T-08`, `TC-T-09`, `TC-T-11`, `TC-T-12`.

---

### `BUILD-04` — ML Failure Forecasting Pipeline, Model Persistence & DB Scoring
- **Goal:** Train and compare `LogisticRegression` (baseline) vs. `RandomForestClassifier` (class-balanced) on chronological split (`80%` train / `20%` holdout test) using causal features, verify `Recall >= 0.85` and `ROC-AUC >= 0.85` (`BR-09`), persist `models/failure_model.joblib`, update `prediction_logs` in `data/app.db`, and expose `What-If` & batch inference functions.
- **Files:** `src/ml_model.py`, `models/failure_model.joblib`, `data/app.db` (`prediction_logs` refreshed)
- **User Stories + Feature IDs:** `US-05`, `US-06`, `US-11`, `US-12`, `US-15` | `FR-01`, `FR-02`, `FR-09`, `FR-10`, `FR-14` (`BR-01`, `BR-02`, `BR-09`, `BR-10`, `BR-13`)
- **Exact Prompt for the AI:**
  > "Implement `src/ml_model.py` with `classify_risk_tier(prob)` (`RULE-01`), `train_and_save_model()` comparing `LogisticRegression` vs. `RandomForestClassifier` on a chronological split of `sensor_readings` joined with `equipment_master`, persisting `models/failure_model.joblib` (with test split predictions, ROC/PR arrays, and feature importances), updating `prediction_logs` in `data/app.db`, `@st.cache_resource load_model_bundle()`, `evaluate_holdout_metrics(bundle, threshold)`, `predict_single_scenario(...)`, and `score_batch_dataframe(bundle, df)`."
- **How to Check It:** Run training script once, verify `models/failure_model.joblib` exists, and run `pytest tests/test_analysis.py -v`.
- **Tests That Must Pass:** `TC-T-10`, `TC-T-13`, `TC-T-14` (plus full `test_analysis.py` pass).

---

### `BUILD-05` — UI Components & Home Overview Page (`UI-01`)
- **Goal:** Finalize reusable `src/ui.py` helpers and build `app.py` (`UI-01`) featuring the Tailwind hero header, 4 fleet KPI cards, zone risk Plotly summary bar, insight box, and About/OQ documentation expander.
- **Files:** `src/ui.py`, `app.py`
- **User Stories + Feature IDs:** `US-01`, `US-04` | `FR-03`, `FR-12` (`BR-03`, `BR-12`)
- **Exact Prompt for the AI:**
  > "Build `app.py` (`UI-01`) with `st.set_page_config(layout='wide')`, shared `init_shared_sidebar_filters()`, Tailwind header + 4 KPI cards (`Monitored Units`, `High Risk Alerts`, `Avg Failure Risk`, `Clean Telemetry Rows`), a Plotly zone risk summary chart, an Insight Box highlighting the highest-risk machine, and an About expander summarizing OQ-01..OQ-10 and the 5 synthetic patterns. Handle empty sidebar selections gracefully without exceptions."
- **How to Check It:** Run `pytest tests/test_app.py -k "tc_t_15 or tc_t_18" -v`.
- **Tests That Must Pass:** `TC-T-15`, `TC-T-18`, `TC-F-03`.

---

### `BUILD-06` — Page 1: Fleet Health Overview, Risk Triage & CSV Export (`UI-02`)
- **Goal:** Build `pages/1_Fleet_Health_Overview.py` displaying ranked 24–48h failure probabilities, dynamic threshold alerts (`0.30–0.90`), category health breakdown, empty-filter guard, and downloadable CSV summary.
- **Files:** `pages/1_Fleet_Health_Overview.py`
- **User Stories + Feature IDs:** `US-04`, `US-05`, `US-06`, `US-15` | `FR-01`, `FR-02`, `FR-03`, `FR-15` (`BR-01`, `BR-02`, `BR-03`, `BR-13`)
- **Exact Prompt for the AI:**
  > "Create `pages/1_Fleet_Health_Overview.py` (`UI-02`) using shared sidebar filters. Compute latest scored status per active machine, render Healthy/Warning/Critical/Active Alerts KPI cards, a horizontal sorted risk bar chart, a stacked machine-type health chart, a color-coded Fleet Risk Ranking & Primary Driver table, and a `st.download_button` exporting the filtered CSV. Handle empty filters cleanly with `st.info`."
- **How to Check It:** Run `AppTest` on `pages/1_Fleet_Health_Overview.py` and verify `TC-T-17` sidebar state filtering.
- **Tests That Must Pass:** `TC-T-16`, `TC-T-17`, `TC-F-01`, `TC-F-02`, `TC-F-03`, `TC-F-04`, `TC-F-15`, `TC-F-16`.

---

### `BUILD-07` — Page 2: Sensor Trends, EDA & Statistical Hypothesis Testing (`UI-03`)
- **Goal:** Build `pages/2_Sensor_EDA_and_Stats.py` with Tab 1 (pre-failure dual time-series trajectories + failure markers) and Tab 2 (healthy vs. failing descriptive stats, boxplots, Pearson/Spearman correlation heatmap, and Welch *t*-test / Mann–Whitney *U* significance cards).
- **Files:** `pages/2_Sensor_EDA_and_Stats.py`
- **User Stories + Feature IDs:** `US-03`, `US-07`, `US-08`, `US-09`, `US-10` | `FR-04`, `FR-05`, `FR-06`, `FR-07` (`BR-04`, `BR-05`, `BR-06`, `BR-07`)
- **Exact Prompt for the AI:**
  > "Create `pages/2_Sensor_EDA_and_Stats.py` (`UI-03`) with two tabs: Tab 1 ('Trend & Pre-Failure Trajectory') lets the user pick a machine and lookback window (`72h Pre-Failure`, `7 Days`, `Full History`) and plots dual-panel Plotly temperature & vibration lines with 6h rolling overlays and vertical failure markers; Tab 2 ('EDA & Statistics') displays grouped healthy vs. pre-failure descriptive statistics, Plotly boxplots, a Pearson/Spearman correlation heatmap toggle, and Welch t-test + Mann-Whitney U significance cards."
- **How to Check It:** Run `AppTest` on `pages/2_Sensor_EDA_and_Stats.py` and verify zero errors across tabs.
- **Tests That Must Pass:** `TC-T-16`, `TC-F-05`, `TC-F-06`, `TC-F-07`, `TC-F-08`.

---

### `BUILD-08` — Page 3: Failure Forecasting ML Insights & Threshold Tuning (`UI-04`)
- **Goal:** Build `pages/3_Failure_Forecasting_ML.py` showcasing Logistic Regression vs. Random Forest holdout metrics, interactive threshold tuning updating Recall/Precision/F1 & Confusion Matrix live, ROC curve, and feature importance ranking.
- **Files:** `pages/3_Failure_Forecasting_ML.py`
- **User Stories + Feature IDs:** `US-11` | `FR-06`, `FR-09` (`BR-06`, `BR-09`)
- **Exact Prompt for the AI:**
  > "Create `pages/3_Failure_Forecasting_ML.py` (`UI-04`) loading the cached model bundle from `src/ml_model.py`. Render KPI cards (Recall, Precision, F1, ROC-AUC), an interactive decision threshold slider (0.30–0.90) that dynamically updates metrics and the Plotly Confusion Matrix heatmap, a comparative ROC curve (LogReg vs Random Forest), a horizontal feature-importance bar chart, and a model comparison table."
- **How to Check It:** Run `AppTest` on `pages/3_Failure_Forecasting_ML.py` and confirm `Recall >= 0.85` & `ROC-AUC >= 0.85`.
- **Tests That Must Pass:** `TC-T-13`, `TC-T-16`, `TC-F-09`.

---

### `BUILD-09` — Page 4: What-If Simulator & Batch CSV Scoring (`UI-05`)
- **Goal:** Build `pages/4_What_If_and_Batch_Scoring.py` with Tab 1 (interactive sensor inputs + Plotly risk gauge + primary driver insight) and Tab 2 (CSV batch upload guarded by `RULE-08`, scored preview table, and CSV download).
- **Files:** `pages/4_What_If_and_Batch_Scoring.py`
- **User Stories + Feature IDs:** `US-12`, `US-15` | `FR-10`, `FR-14`, `FR-15` (`BR-10`, `BR-13`)
- **Exact Prompt for the AI:**
  > "Create `pages/4_What_If_and_Batch_Scoring.py` (`UI-05`) with two tabs: Tab 1 ('What-If Risk Simulator') accepts `machine_type`, `temperature_c`, `vibration_mms`, `rpm`, `load_pct`, and `operating_hours` and renders a Plotly 0–100% risk gauge + risk tier + primary driver card; Tab 2 ('Batch CSV Scoring & Download') accepts CSV uploads, validates via `validate_batch_csv()` (`RULE-08`) with clear error messages on malformed files, scores valid batches, and provides a CSV download button + downloadable sample template."
- **How to Check It:** Run `AppTest` on `pages/4_What_If_and_Batch_Scoring.py` and verify valid/invalid CSV paths.
- **Tests That Must Pass:** `TC-T-06`, `TC-T-14`, `TC-T-16`, `TC-F-10`, `TC-F-11`.

---

### `BUILD-10` — Page 5: Maintenance Pareto & Data Quality Audit (`UI-06`)
- **Goal:** Build `pages/5_Maintenance_and_Data_Audit.py` with Tab 1 (failure mode Pareto by machine type, pre/post repair sensor comparison, downtime table) and Tab 2 (raw CSV defects vs. cleaned SQLite 0-violation audit).
- **Files:** `pages/5_Maintenance_and_Data_Audit.py`
- **User Stories + Feature IDs:** `US-02`, `US-13`, `US-14`, `US-16` | `FR-08`, `FR-11`, `FR-13` (`BR-08`, `BR-11`, `BR-12`)
- **Exact Prompt for the AI:**
  > "Create `pages/5_Maintenance_and_Data_Audit.py` (`UI-06`) with two tabs: Tab 1 ('Maintenance & Repair Impact') renders a Failure Mode Pareto bar + cumulative % Plotly chart, a Pre- vs. Post-Repair 24h mean temperature/vibration grouped comparison chart, and a downtime summary table; Tab 2 ('Data Quality Audit') runs `clean_sensor_dataframe()` on `data/sensor_readings_raw.csv` to contrast injected raw defects (missing, duplicates, outliers) against `data/app.db` (`0` FK/range violations)."
- **How to Check It:** Run `AppTest` on `pages/5_Maintenance_and_Data_Audit.py` and verify counts match `validation_report.txt`.
- **Tests That Must Pass:** `TC-T-05`, `TC-T-09`, `TC-T-12`, `TC-T-16`, `TC-F-12`, `TC-F-13`, `TC-F-14`.

---

### `BUILD-11` — Full Automated QA Run, Functional Walkthrough & Bug Fixes
- **Goal:** Execute the complete `pytest` + `AppTest` suite (`TC-T-01`–`TC-T-18`), launch and verify the live Streamlit app across all 16 functional scenarios (`TC-F-01`–`TC-F-16`), fix any defects, and record final test evidence in `docs/15_Build_Test_Fix_Report.docx`.
- **Files:** `tests/*.py`, `docs/15_Build_Test_Fix_Report.docx`
- **User Stories + Feature IDs:** `US-16` | All `FR-01`–`FR-15` (`BR-01`–`BR-13`)
- **Exact Prompt for the AI:**
  > "Run `pytest -v` across `tests/test_data.py`, `tests/test_analysis.py`, and `tests/test_app.py`. Fix any failing assertions or UI/runtime warnings until 18/18 technical tests pass. Start the Streamlit app locally to verify HTTP 200 & functional paths (`TC-F-01`..`TC-F-16`) and document all pass/fail results and fixes in `docs/15_Build_Test_Fix_Report.docx`."
- **How to Check It:** `pytest -v` exits with code `0` and `18 passed` (zero skipped/failed).
- **Tests That Must Pass:** All `TC-T-01`–`TC-T-18` and `TC-F-01`–`TC-F-16`.

---

### `BUILD-12` — `README.md`, GitHub Push & Streamlit Community Cloud Deploy
- **Goal:** Write a comprehensive `README.md`, verify `.gitignore` / repo size (`<25 MB`), push to GitHub, deploy to Streamlit Community Cloud, verify the live public URL, and document deployment in `docs/16_Deployment_Guide.docx`.
- **Files:** `README.md`, `.gitignore`, `docs/16_Deployment_Guide.docx`
- **User Stories + Feature IDs:** Project-wide release | `SC-07`
- **Exact Prompt for the AI:**
  > "Create `README.md` with project overview, architecture, local setup/test commands, synthetic data disclaimer, and live Streamlit Cloud URL placeholder. Verify repo hygiene (`.gitignore` excludes `__pycache__`, `.venv`), guide GitHub push and Streamlit Community Cloud deployment (`app.py`), and generate `docs/16_Deployment_Guide.docx`."
- **How to Check It:** Public Streamlit Community Cloud URL loads without errors across all 6 screens.
- **Tests That Must Pass:** Smoke verification of live deployed app + `pytest -v` clean on final commit.

---

## 4. Definition of Done (DoD)

The project build is **DONE** only when ALL criteria below are satisfied:
1. **Must-Have Business Requirements:** 100% of all 8 `Must` BRs (`BR-01`, `BR-02`, `BR-03`, `BR-04`, `BR-06`, `BR-07`, `BR-09`, `BR-12`)—plus all implemented `Should`/`Could` features—work end-to-end across `UI-01`–`UI-06`.
2. **Operational Questions Answered:** All 10 Operational Questions (`OQ-01`–`OQ-10`) are visibly answered via interactive Plotly charts, statistical summaries, and ML predictions.
3. **ML Performance Gate:** Holdout model achieves `Recall >= 0.85` and `ROC-AUC >= 0.85` (`BR-09`) with zero data leakage.
4. **Automated & Functional QA:** `pytest -v` passes **100% (18/18)** across `test_data.py`, `test_analysis.py`, and `test_app.py`, `< 3.0s` cached load latency passes (`TC-T-18`), and all **16/16** functional tests (`TC-F-01`–`TC-F-16`) pass.
5. **Data & Security Integrity:** `PRAGMA foreign_key_check` returns `0` violations, zero PII exists, HTML templates escape inputs, and SQLite queries are parameterized.
6. **Live Cloud & Documentation:** App is live on Streamlit Community Cloud, `README.md` is complete, and Step 15–18 docs are ready for ABES submission.

---

## 5. Essential Commands Reference

```powershell
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate synthetic SQLite DB, CSVs & Excel workbook (Seed 42)
python src/generate_data.py

# 3. Train / refresh ML pipeline & scored prediction_logs
python -m src.ml_model

# 4. Run full automated pytest + Streamlit AppTest suite
pytest -v

# 5. Launch the multipage Streamlit application locally
streamlit run app.py
```

---

## 6. Viva Preparation Notes (10 Likely Questions & Short Answers)

1. **Q: What problem does your system solve, and why is predictive maintenance better than reactive or calendar-based maintenance?**  
   **A:** Reactive maintenance waits for breakdowns (high downtime), while calendar maintenance wastes healthy parts. Our system uses hourly temperature and vibration telemetry to forecast failures 24–48 hours early so crews intervene only when risk is real.

2. **Q: Why did you choose SQLite (`data/app.db`) instead of loading CSV files directly in Streamlit?**  
   **A:** SQLite enforces schema integrity (`PRIMARY KEY`, `FOREIGN KEY`, `CHECK`, `UNIQUE`), supports indexed SQL joins (`vw_equipment_analytics`, 37 columns), and ships cleanly inside the GitHub repo for Streamlit Community Cloud without external DB hosting.

3. **Q: Why is `failure_within_24h` imbalanced (~4.17% positive), and how do you handle it in ML evaluation?**  
   **A:** Real breakdowns are rare compared to normal operating hours (`750` vs `17,250` rows). Raw Accuracy is misleading (`95.8%` if predicting all zeros), so we use class-weighted training and prioritize **Recall (`>= 0.85`)**, **F1-Score**, and **ROC-AUC (`>= 0.85`)**.

4. **Q: How did you prevent data leakage when engineering rolling features and splitting train/test data?**  
   **A:** Rolling means/stds (`6h`/`12h`/`24h`) use strictly **causal trailing windows** grouped per `machine_id`, and ML evaluation uses a **chronological time-based split** (never random shuffling across adjacent correlated hours).

5. **Q: Why use both Welch's *t*-test and the Mann–Whitney *U* test for `OQ-06`?**  
   **A:** Welch's *t*-test handles unequal variances between healthy and pre-failure samples, while the non-parametric Mann–Whitney *U* test confirms statistical significance (`p < 0.05`) even when sensor distributions are skewed.

6. **Q: Why does `data/sensor_readings_raw.csv` contain missing values, duplicates, and outliers while `data/app.db` is clean?**  
   **A:** Raw telemetry demonstrates our reproducible cleaning pipeline (`clean_sensor_dataframe()` removing 3 duplicate timestamps, handling 450 missing cells, and filtering 6 `RULE-03` physical outliers) before clean rows satisfy SQLite `NOT NULL`/`CHECK`/`UNIQUE` constraints.

7. **Q: How does `src/ui.py` style header and KPI cards with Tailwind without breaking Streamlit's layout?**  
   **A:** `src/ui.py` embeds Tailwind CDN utility-styled HTML inside `st.iframe` (with `html.escape()` XSS protection and offline fallback CSS), keeping responsive `grid-cols-1 sm:grid-cols-2 lg:grid-cols-4` cards isolated from Streamlit's DOM.

8. **Q: How do sidebar filters stay synchronized across your 6 multipage screens?**  
   **A:** `init_shared_sidebar_filters()` binds `selected_zones`, `selected_types`, and `alert_threshold` to `st.session_state` keys, persisting user selections automatically across page switches.

9. **Q: How do you test a Streamlit multipage app automatically without manual clicking?**  
   **A:** Using `streamlit.testing.v1.AppTest` inside `tests/test_app.py`, which executes `app.py` and all 5 `pages/*.py` files headlessly, checks `not at.exception`, verifies filter state changes, and enforces `< 3.0s` render latency.

10. **Q: How does your Requirements Traceability Matrix (`04_Traceability_Matrix.xlsx`) prove completeness?**  
    **A:** Every Operational Question (`OQ-01`–`OQ-10`), HMW (`HMW-01`–`HMW-10`), and Business Requirement (`BR-01`–`BR-13`) traces forward to SQLite `table.column`, User Stories (`US-01`–`US-16`), UI screens (`UI-01`–`UI-06`), and test cases (`TC-F-*` / `TC-T-*`) with zero coverage gaps (`CHK-01`–`CHK-06 = PASS`).
