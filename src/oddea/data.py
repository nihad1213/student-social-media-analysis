"""ODDEA data access and shared helpers for every analysis in src/oddea/.

ODDEA is the GPA survey: 158 students, a GPA band (Below 3.00 / 3.00-3.50 / Above 3.50), background
questions, which apps they use, when they use them and on which devices.
"""

import sys
from functools import partial

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from src import config, reporting  # noqa: E402
from src.encoding import encode_oddea  # noqa: E402

AREA = "oddea"
save_table = partial(reporting.save_table, area=AREA)
save_figure = partial(reporting.save_figure, area=AREA)
section = reporting.section

_APP_NAMES = {
    "tiktok": "TikTok", "youtube": "YouTube", "whatsapp": "WhatsApp", "wechat": "WeChat",
    "linkedin": "LinkedIn", "x": "X", "qq": "QQ", "qzone": "Qzone", "xiaohongshu": "Xiaohongshu",
    "teams": "Teams", "imo": "imo",
}  # fmt: skip

TIME_NAMES = {
    "time_early_morning": "6-9 AM", "time_late_morning": "9 AM-12 PM", "time_early_afternoon": "12-3 PM",
    "time_late_afternoon": "3-6 PM", "time_evening": "5-9 PM", "time_late_night": "9 PM-12 AM",
    "time_after_midnight": "12-6 AM",
}  # fmt: skip

DEVICE_NAMES = {"device_smartphone": "Smartphone", "device_tablet": "Tablet", "device_laptop": "Laptop", "device_desktop": "Desktop"}

NICE = {
    "usage": "Daily usage time", "n_apps": "Number of apps", "n_time_slots": "Number of time slots",
    "n_devices": "Number of devices", "age": "Age", "family": "Family status", "year": "Year of study",
    "is_female": "Female", "is_myanmar": "Home country: Myanmar",
}  # fmt: skip


def app_name(column: str) -> str:
    key = column.removeprefix("app_")
    return _APP_NAMES.get(key, key.capitalize())


def feature_label(column: str) -> str:
    """Readable name for any model feature."""
    if column in NICE:
        return NICE[column]
    if column.startswith("app_"):
        return f"Uses {app_name(column)}"
    if column in TIME_NAMES:
        return f"Active {TIME_NAMES[column]}"
    if column in DEVICE_NAMES:
        return f"Uses {DEVICE_NAMES[column].lower()}"
    return column


def load_oddea() -> pd.DataFrame:
    """Cleaned ODDEA data plus numeric columns.

    Added: gpa (0 below 3.00, 1 middle, 2 above 3.50), high_gpa, low_gpa, usage (0-3), age (0-2),
    family (0-2), year, n_apps, n_time_slots, n_devices, is_myanmar, is_female.
    """
    if not config.ODDEA_CLEAN_CSV.exists():
        sys.exit("Missing cleaned data. Run `python -m src.make_dataset` first.")
    out = encode_oddea(pd.read_csv(config.ODDEA_CLEAN_CSV))
    out["low_gpa"] = (out["gpa"] == 0).astype(int)
    return out


def app_columns(df: pd.DataFrame, min_users: int = 1) -> list[str]:
    return [c for c in df.columns if c.startswith("app_") and df[c].sum() >= min_users]


def binary_feature_columns(df: pd.DataFrame, min_users: int = 10) -> list[str]:
    """Apps, time slots and devices used by at least `min_users` and not by everyone minus `min_users`."""
    cols = [c for c in df.columns if c.startswith(("app_", "time_", "device_"))]
    return [c for c in cols if min_users <= df[c].sum() <= len(df) - min_users]


def add_country_group(df: pd.DataFrame, min_students: int = 7) -> pd.DataFrame:
    """Add `country_group`: countries with fewer than `min_students` become "Other countries"."""
    out = df.copy()
    counts = out.home_country.value_counts()
    out["country_group"] = np.where(out.home_country.isin(counts[counts >= min_students].index), out.home_country, "Other countries")
    return out
