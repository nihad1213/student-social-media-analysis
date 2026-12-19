"""Tests for the ordinal encodings."""

import pandas as pd
import pytest

from src import encoding as enc


def make_dhaka(n: int = 3) -> pd.DataFrame:
    data = {c: ["Rarely", "Often", "Always"][:n] for c in enc.DHAKA_FREQUENCY_COLUMNS}
    data.update({c: ["Not at all", "Moderately", "Significantly"][:n] for c in enc.DHAKA_EXTENT_COLUMNS})
    data["SocialMediaHours"] = ["Less than 1 hour", "1–3 hours", "More than 3 hours"][:n]
    data["AgeGroup"] = ["Below 18", "18–24", "25–34"][:n]
    return pd.DataFrame(data)


def test_encode_dhaka_maps_in_order():
    out = enc.encode_dhaka(make_dhaka())
    assert out["AcademicImpact"].tolist() == [0, 2, 3]
    assert out["ProductivityImpact"].tolist() == [0, 2, 3]
    assert out["SocialMediaHours"].tolist() == [0, 1, 2]
    assert out["AgeGroup"].tolist() == [0, 1, 2]


def test_encode_dhaka_distraction_index_is_mean_of_items():
    out = enc.encode_dhaka(make_dhaka())
    assert out["DistractionIndex"].tolist() == pytest.approx([0.0, 2.0, 3.0])


def test_encode_dhaka_rejects_unknown_answer():
    df = make_dhaka()
    df.loc[0, "Procrastination"] = "Q15. How often ...?"
    with pytest.raises(ValueError, match="Procrastination"):
        enc.encode_dhaka(df)


def make_oddea() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gpa_band": ["Above 3.50", "3.00-3.50", "Below 3.00"],
            "daily_usage_time": ["1-2 hours", "5-6 hours", "More than 6 hours"],
            "age_group": ["18-20", "21-23", "24 And Above"],
            "family_status": ["Lower than 50%", "Richest 25%-50%", "Richest 25%"],
            "year_of_study": ["1st Year", "3rd Year", "5th Year"],
            "home_country": ["Myanmar", "Thailand", "Myanmar"],
            "gender": ["Female", "Male", "Female"],
            "app_facebook": [1, 0, 1],
            "app_tiktok": [1, 1, 0],
            "time_late_night": [1, 0, 0],
            "device_phone": [1, 1, 1],
        }
    )


def test_encode_oddea_adds_numeric_columns():
    out = enc.encode_oddea(make_oddea())
    assert out["gpa"].tolist() == [2, 1, 0]
    assert out["usage"].tolist() == [0, 2, 3]
    assert out["year"].tolist() == [1, 3, 5]
    assert out["high_gpa"].tolist() == [1, 0, 0]
    assert out["is_myanmar"].tolist() == [1, 0, 1]
    assert out["is_female"].tolist() == [1, 0, 1]


def test_encode_oddea_counts():
    out = enc.encode_oddea(make_oddea())
    assert out["n_apps"].tolist() == [2, 1, 1]
    assert out["n_time_slots"].tolist() == [1, 0, 0]
    assert out["n_devices"].tolist() == [1, 1, 1]


def test_encode_oddea_keeps_input_unchanged_and_rejects_unknown():
    raw = make_oddea()
    snapshot = raw.copy()
    enc.encode_oddea(raw)
    pd.testing.assert_frame_equal(raw, snapshot)
    raw.loc[0, "gpa_band"] = "Above 4.00"
    with pytest.raises(ValueError, match="gpa"):
        enc.encode_oddea(raw)
