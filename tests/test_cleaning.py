"""Tests for src/cleaning.py using small hand-made DataFrames (no real data files needed)."""

import pandas as pd
import pytest

from src.cleaning import (
    _ODDEA_APPS,
    _ODDEA_DEVICES,
    _ODDEA_REDUNDANT_TEXT,
    _ODDEA_TIME_OF_DAY,
    clean_dhaka,
    clean_oddea,
)

# ---------------------------------------------------------------------------
# Dhaka
# ---------------------------------------------------------------------------


def make_dhaka() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Gender": ["Male ", "Female", "Female", "Male", "Male", "Female"],
            "UsageLimitation": [
                "Often",
                "Rarely",
                "Rarely",  # exact duplicate of the row above
                "Q15. How often do you try to limit social media usage during study sessions?",
                None,
                "Always",
            ],
            "AcademicImpact": ["Sometimes", "Often", "Often", "Rarely", "Always", "Sometimes"],
        }
    )


def test_dhaka_strips_spaces():
    out = clean_dhaka(make_dhaka())
    assert "Male " not in out["Gender"].tolist()
    assert "Male" in out["Gender"].tolist()


def test_dhaka_drops_question_text_rows():
    out = clean_dhaka(make_dhaka())
    assert not out["UsageLimitation"].str.startswith("Q15.").any()


def test_dhaka_drops_missing_rows():
    out = clean_dhaka(make_dhaka())
    assert out.isna().sum().sum() == 0


def test_dhaka_drops_duplicates():
    out = clean_dhaka(make_dhaka())
    # 6 rows - 1 question row - 1 missing row - 1 duplicate = 3
    assert len(out) == 3
    assert not out.duplicated().any()


def test_dhaka_can_keep_duplicates():
    out = clean_dhaka(make_dhaka(), drop_duplicates=False)
    assert len(out) == 4


def test_dhaka_does_not_modify_input():
    raw = make_dhaka()
    snapshot = raw.copy()
    clean_dhaka(raw)
    pd.testing.assert_frame_equal(raw, snapshot)


def test_dhaka_resets_index():
    out = clean_dhaka(make_dhaka())
    assert out.index.tolist() == list(range(len(out)))


# ---------------------------------------------------------------------------
# ODDEA
# ---------------------------------------------------------------------------


def make_oddea(n: int = 4) -> pd.DataFrame:
    """A small frame with the same column names as the real ODDEA sheet."""
    data = {
        "Consent to take part in research": ["Yes, Consent"] * n,  # constant
        "Major": ["International Business"] * n,  # constant
        "Current Year of Study": ["1st Year", "2nd Year", "3rd Year", "4th Year"][:n],
        "Latest GPA": ["Above 3.50", "3.00 - 3.50", "Below 3.00", "Above 3.50"][:n],
        "Home Countries": ["Myanmar", "Bangladesh ", "Bangladesh", "China"][:n],
        "Age": ["18 - 20", "21- 23", "24 And Above", "21- 23"][:n],
        "Gender": ["Female", "Male", "Female", "Male"][:n],
        "Estimated Family Fortune / Family Status": (["Richest 25%", "Lower than 50%"] * 2)[:n],
        "How much time do you spend on social media on average per day?": (["3 - 4 hours", "5 - 6 hours"] * 2)[:n],
    }
    for text_col in _ODDEA_REDUNDANT_TEXT:
        # Different per row (like the real data), so only the explicit drop can remove them
        data[text_col] = [f"answer {j}" for j in range(n)]

    for i, app in enumerate(_ODDEA_APPS):
        data[app] = [0] * n if app == "Likee" else [(i + j) % 2 for j in range(n)]  # Likee is constant
    for i, dev in enumerate(_ODDEA_DEVICES):
        data[dev] = [(i + j) % 2 for j in range(n)]
    for i, prefix in enumerate(_ODDEA_TIME_OF_DAY):
        data[f"{prefix} (some hours)"] = [(i + j) % 2 for j in range(n)]
    return pd.DataFrame(data)


def test_oddea_renames_columns_to_snake_case():
    out = clean_oddea(make_oddea())
    expected = {"gpa_band", "age_group", "home_country", "daily_usage_time", "app_facebook", "app_x"}
    expected |= {"device_laptop", "time_early_morning", "time_after_midnight"}
    assert expected <= set(out.columns)


def test_oddea_drops_redundant_text_columns():
    out = clean_oddea(make_oddea())
    assert not any("Select all that apply" in c for c in out.columns)


def test_oddea_drops_constant_columns():
    out = clean_oddea(make_oddea())
    assert "app_likee" not in out.columns
    assert not any(c in out.columns for c in ("Consent to take part in research", "Major"))
    assert all(out[c].nunique() > 1 for c in out.columns)


def test_oddea_normalises_text_values():
    out = clean_oddea(make_oddea())
    assert out["age_group"].tolist() == ["18-20", "21-23", "24 And Above", "21-23"]
    assert out["gpa_band"].tolist() == ["Above 3.50", "3.00-3.50", "Below 3.00", "Above 3.50"]
    # "Bangladesh " and "Bangladesh" are the same country after stripping
    assert out["home_country"].value_counts()["Bangladesh"] == 2


def test_oddea_drops_rows_with_missing_values():
    raw = make_oddea()
    raw.loc[0, "Gender"] = None
    out = clean_oddea(raw)
    assert len(out) == 3
    assert out.isna().sum().sum() == 0


def test_oddea_does_not_modify_input():
    raw = make_oddea()
    snapshot = raw.copy()
    clean_oddea(raw)
    pd.testing.assert_frame_equal(raw, snapshot)


def test_oddea_fails_clearly_when_time_column_missing():
    raw = make_oddea().drop(columns=["Evening (some hours)"])
    with pytest.raises(ValueError, match="Evening"):
        clean_oddea(raw)
