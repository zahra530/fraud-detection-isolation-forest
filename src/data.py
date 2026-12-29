"""Loading and checking the transaction table."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

DATA_URL = ("https://raw.githubusercontent.com/nsethi31/"
            "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv")
DEFAULT_PATH = Path("data/creditcard.csv")


def ensure_dataset(path: Path = DEFAULT_PATH) -> Path:
    """Download the public dataset if it is not already on disk."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, path)
    return path


def load(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    """Read the CSV and fail loudly if the shape is not what we expect."""
    frame = pd.read_csv(path)
    required = {"Time", "Amount", "Class"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if frame["Class"].nunique() != 2:
        raise ValueError("Class column should hold 0 and 1")
    return frame


def summarise(frame: pd.DataFrame) -> dict:
    """Counts worth printing before any modelling."""
    frauds = int(frame["Class"].sum())
    return {
        "rows": int(len(frame)),
        "frauds": frauds,
        "fraud_rate_pct": round(100 * frauds / len(frame), 3),
        "seconds_covered": int(frame["Time"].max() - frame["Time"].min()),
    }
