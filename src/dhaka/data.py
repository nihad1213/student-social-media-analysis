"""Dhaka data access and shared helpers for every analysis in src/dhaka/.

Dhaka is the productivity survey: 369 different answer patterns (1492 rows before removing exact
duplicates) from students in Dhaka. Answers are ordered categories (Rarely < Sometimes < ...).
The outcomes (AcademicImpact, ProductivityImpact) are what students *say* social media does to
them, not a measured GPA.
"""

import sys
from functools import partial

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from src import config, reporting
from src.cleaning import clean_dhaka
from src.data_loading import read_dhaka_raw
from src.encoding import DHAKA_INDEX_COLUMNS, DHAKA_LABELS, DHAKA_TARGETS, encode_dhaka

AREA = "dhaka"
save_table = partial(reporting.save_table, area=AREA)
save_figure = partial(reporting.save_figure, area=AREA)
section = reporting.section

HABITS = list(DHAKA_INDEX_COLUMNS)
TARGETS = list(DHAKA_TARGETS)
HOURS_NAMES = ["Less than 1 hour", "1-3 hours", "More than 3 hours"]
AGE_NAMES = ["Below 18", "18-24", "25-34"]
FREQ_NAMES = ["Rarely", "Sometimes", "Often", "Always"]
EXTENT_NAMES = ["Not at all", "Slightly", "Moderately", "Significantly"]
LABELS = dict(DHAKA_LABELS, DistractionIndex="Distraction index (mean of 11 habits)")


def label(column: str) -> str:
    """Readable name for any column."""
    return LABELS.get(column, column)


def load_dhaka() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(cleaned data as text, the same data as ordinal integers plus DistractionIndex)."""
    if not config.DHAKA_CLEAN_CSV.exists():
        sys.exit("Missing cleaned data. Run `python -m src.make_dataset` first.")
    clean = pd.read_csv(config.DHAKA_CLEAN_CSV)
    return clean, encode_dhaka(clean)


def load_frame() -> pd.DataFrame:
    """One table: ordinal integers for every scale, text for Gender and MostUsedPlatform, plus flags.

    Added: DistractionIndex (mean of the 11 habits), high_academic / high_productivity
    (answer is Often/Always or Moderately/Significantly), heavy (more than 3 hours),
    is_female, under_25 (Below 18 or 18-24).
    """
    clean, coded = load_dhaka()
    out = coded.copy()
    out["Gender"] = clean["Gender"]
    out["MostUsedPlatform"] = clean["MostUsedPlatform"]
    out["high_academic"] = (out["AcademicImpact"] >= 2).astype(int)
    out["high_productivity"] = (out["ProductivityImpact"] >= 2).astype(int)
    out["heavy"] = (out["SocialMediaHours"] == 2).astype(int)
    out["is_female"] = (out["Gender"] == "Female").astype(int)
    out["under_25"] = (out["AgeGroup"] <= 1).astype(int)
    return out


def load_all_rows() -> pd.DataFrame:
    """Cleaned data WITHOUT removing duplicate rows (1492 rows), as ordinal integers.

    Needs the raw CSV in data/raw/. The extra column `copies` says how many rows share the same
    answers, and `pattern_id` identifies the answer pattern.
    """
    if not config.DHAKA_CSV.exists():
        sys.exit("Missing raw Dhaka CSV in data/raw/.")
    clean = clean_dhaka(read_dhaka_raw(), drop_duplicates=False)
    out = encode_dhaka(clean)
    out["Gender"] = clean["Gender"]
    out["MostUsedPlatform"] = clean["MostUsedPlatform"]
    key = clean.astype(str).agg("|".join, axis=1)
    out["pattern_id"] = pd.factorize(key)[0]
    out["copies"] = out.groupby("pattern_id")["pattern_id"].transform("size")
    return out


def partial_spearman(x, y, controls: pd.DataFrame) -> float:
    """Spearman correlation of x and y after removing the linear effect of the ranked controls."""
    rx, ry = pd.Series(np.asarray(x)).rank().to_numpy(), pd.Series(np.asarray(y)).rank().to_numpy()
    c = controls.rank().to_numpy(dtype=float)
    c = np.column_stack([np.ones(len(c)), c])
    res_x = rx - c @ np.linalg.lstsq(c, rx, rcond=None)[0]
    res_y = ry - c @ np.linalg.lstsq(c, ry, rcond=None)[0]
    denom = np.sqrt((res_x**2).sum() * (res_y**2).sum())
    return float((res_x * res_y).sum() / denom) if denom > 0 else float("nan")


def partial_spearman_ci(x, y, controls: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI for `partial_spearman`."""
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        vals.append(partial_spearman(x[i], y[i], controls.iloc[i].reset_index(drop=True)))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
