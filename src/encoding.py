"""Ordinal encodings and derived features for the cleaned datasets.

Survey answers are ordered categories ("Rarely" < "Sometimes" < ...). Here they become small
integers (0, 1, 2, ...) so correlations and models can use the order.
"""

import pandas as pd

# Dhaka productivity survey
FREQUENCY = {"Rarely": 0, "Sometimes": 1, "Often": 2, "Always": 3}
EXTENT = {"Not at all": 0, "Slightly": 1, "Moderately": 2, "Significantly": 3}
DHAKA_HOURS = {"Less than 1 hour": 0, "1–3 hours": 1, "More than 3 hours": 2}
DHAKA_AGE = {"Below 18": 0, "18–24": 1, "25–34": 2}

DHAKA_FREQUENCY_COLUMNS = [
    "UsageDuringStudy", "Procrastination", "CheckingDuringStudy", "NotificationDisruption",
    "Multitasking", "TimeLost", "StudyDelay", "UsageLimitation", "AcademicImpact", "BreakFrequency",
]
DHAKA_EXTENT_COLUMNS = [
    "FocusReduction", "CourseworkDistraction", "TimeManagementDifficulty",
    "ProductivityWithoutSM", "ProductivityImpact",
]

DHAKA_INDEX_COLUMNS = [
    "UsageDuringStudy", "Procrastination", "CheckingDuringStudy", "NotificationDisruption",
    "Multitasking", "TimeLost", "StudyDelay", "BreakFrequency", "FocusReduction",
    "CourseworkDistraction", "TimeManagementDifficulty",
]

DHAKA_TARGETS = ["AcademicImpact", "ProductivityImpact"]

DHAKA_LABELS = {
    "UsageDuringStudy": "Uses social media while studying",
    "Procrastination": "Procrastinates because of it",
    "CheckingDuringStudy": "Checks it in class / while studying",
    "NotificationDisruption": "Notifications interrupt focus",
    "Multitasking": "Multitasks with it",
    "TimeLost": "Loses track of study time",
    "StudyDelay": "Delays starting to study",
    "UsageLimitation": "Tries to limit usage",
    "AcademicImpact": "Academic performance impact",
    "BreakFrequency": "Takes study breaks for it",
    "FocusReduction": "Reduces concentration",
    "CourseworkDistraction": "Distracts from coursework",
    "TimeManagementDifficulty": "Time-management difficulty",
    "ProductivityWithoutSM": "More productive without it",
    "ProductivityImpact": "Productivity impact",
    "SocialMediaHours": "Daily hours on social media",
    "AgeGroup": "Age group (older = higher)",
}


def encode_dhaka(df: pd.DataFrame) -> pd.DataFrame:
    """Return the ordinal columns of the cleaned Dhaka data as integers.

    Raises ValueError if a value is not in the expected answer list.
    """
    out = pd.DataFrame(index=df.index)
    for col in DHAKA_FREQUENCY_COLUMNS:
        out[col] = df[col].map(FREQUENCY)
    for col in DHAKA_EXTENT_COLUMNS:
        out[col] = df[col].map(EXTENT)
    out["SocialMediaHours"] = df["SocialMediaHours"].map(DHAKA_HOURS)
    out["AgeGroup"] = df["AgeGroup"].map(DHAKA_AGE)

    bad = out.columns[out.isna().any()].tolist()
    if bad:
        raise ValueError(f"Unexpected answer values in columns: {bad}")
    out = out.astype(int)
    out["DistractionIndex"] = out[DHAKA_INDEX_COLUMNS].mean(axis=1)
    return out


# ODDEA GPA survey
GPA = {"Below 3.00": 0, "3.00-3.50": 1, "Above 3.50": 2}
USAGE = {"1-2 hours": 0, "3-4 hours": 1, "5-6 hours": 2, "More than 6 hours": 3}
ODDEA_AGE = {"18-20": 0, "21-23": 1, "24 And Above": 2}
FAMILY = {"Lower than 50%": 0, "Richest 25%-50%": 1, "Richest 25%": 2}
YEAR = {"1st Year": 1, "2nd Year": 2, "3rd Year": 3, "4th Year": 4, "5th Year": 5}


def encode_oddea(df: pd.DataFrame) -> pd.DataFrame:
    """Add numeric versions of the ordinal columns and a few counts to the cleaned ODDEA data."""
    out = df.copy()
    mappings = {
        "gpa": ("gpa_band", GPA),
        "usage": ("daily_usage_time", USAGE),
        "age": ("age_group", ODDEA_AGE),
        "family": ("family_status", FAMILY),
        "year": ("year_of_study", YEAR),
    }
    for new, (col, mapping) in mappings.items():
        out[new] = df[col].map(mapping)
    bad = [new for new in mappings if out[new].isna().any()]
    if bad:
        raise ValueError(f"Unexpected answer values for: {bad}")

    app_cols = [c for c in df.columns if c.startswith("app_")]
    slot_cols = [c for c in df.columns if c.startswith("time_")]
    device_cols = [c for c in df.columns if c.startswith("device_")]
    out["n_apps"] = df[app_cols].sum(axis=1)
    out["n_time_slots"] = df[slot_cols].sum(axis=1)
    out["n_devices"] = df[device_cols].sum(axis=1)
    out["is_myanmar"] = (df["home_country"] == "Myanmar").astype(int)
    out["is_female"] = (df["gender"] == "Female").astype(int)
    out["high_gpa"] = (out["gpa"] == GPA["Above 3.50"]).astype(int)
    return out
