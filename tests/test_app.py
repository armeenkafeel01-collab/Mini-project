"""
Streamlit AppTest multipage smoke, rendering, filter, and load-latency tests (TC-T-15 to TC-T-18).
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PAGE_FILES = [
    "app.py",
    "pages/1_Fleet_Health_Overview.py",
    "pages/2_Sensor_EDA_and_Stats.py",
    "pages/3_Failure_Forecasting_ML.py",
    "pages/4_What_If_and_Batch_Scoring.py",
    "pages/5_Maintenance_and_Data_Audit.py",
]


def test_tc_t_15_app_entrypoint_starts_without_exception() -> None:
    """TC-T-15: Verify main app.py starts cleanly via Streamlit AppTest with zero exceptions."""
    app_path = PROJECT_ROOT / "app.py"
    assert app_path.exists(), f"Missing entrypoint {app_path}"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception, f"Uncaught exception in app.py: {at.exception}"


@pytest.mark.parametrize("rel_path", PAGE_FILES)
def test_tc_t_16_every_page_renders_cleanly(rel_path: str) -> None:
    """TC-T-16: Verify every multipage Streamlit script renders with zero uncaught exceptions."""
    page_path = PROJECT_ROOT / rel_path
    assert page_path.exists(), f"Missing page file {page_path}"
    at = AppTest.from_file(str(page_path), default_timeout=15)
    at.run()
    assert not at.exception, f"Uncaught exception in {rel_path}: {at.exception}"


def test_tc_t_17_sidebar_filter_interaction_updates_state() -> None:
    """TC-T-17: Verify shared sidebar zone filter updates st.session_state without errors."""
    page_path = PROJECT_ROOT / "pages/1_Fleet_Health_Overview.py"
    assert page_path.exists(), f"Missing page file {page_path}"
    at = AppTest.from_file(str(page_path), default_timeout=15)
    at.run()
    assert not at.exception
    if len(at.multiselect) > 0:
        at.multiselect[0].select("Zone-A Machining").run()
        assert not at.exception
        assert at.session_state["selected_zones"] == ["Zone-A Machining"]


def test_tc_t_18_page_load_latency_under_3_seconds() -> None:
    """TC-T-18: Verify cached page render completes in under 3.0 seconds."""
    app_path = PROJECT_ROOT / "app.py"
    assert app_path.exists(), f"Missing entrypoint {app_path}"
    # Warm cache once, then measure interactive/cached page execution time
    warm = AppTest.from_file(str(app_path), default_timeout=15)
    warm.run()

    t0 = time.perf_counter()
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    elapsed = time.perf_counter() - t0
    assert not at.exception
    assert elapsed < 3.0, f"App render took {elapsed:.2f}s (budget < 3.0s)"
