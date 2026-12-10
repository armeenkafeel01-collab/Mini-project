"""
SQLite database utilities for the Predictive Maintenance & Failure Forecasting System.

Resolves `data/app.db` relative to repository root so multipage Streamlit scripts
and pytest suites work identically from any working directory.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "app.db"


@contextmanager
def get_connection(read_only: bool = True, db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled."""
    target = Path(db_path) if db_path else DB_PATH
    if not target.exists():
        raise FileNotFoundError(f"SQLite database not found at {target}")

    if read_only:
        uri = f"file:{target.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(target), check_same_thread=False)

    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
    finally:
        conn.close()


def query_df(
    sql: str,
    params: Optional[Sequence[Any]] = None,
    read_only: bool = True,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute a parameterized SQL query and return a pandas DataFrame."""
    with get_connection(read_only=read_only, db_path=db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)
