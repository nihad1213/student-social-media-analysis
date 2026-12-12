"""Cleaning functions: raw DataFrame in, clean DataFrame out. No file reading or writing here."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

_QUESTION_TEXT = r"^Q\d+\."

# Dhaka Productivity Survey
def clean_dhaka(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean the Dhaka productivity survey.

    Steps:
      1. strip extra spaces from all text values
      2. drop rows where a cell holds question text instead of an answer
      3. drop rows with missing values
      4. drop exact duplicate rows (optional)
    """
    out = df.copy()
    logger.info("Dhaka: start with %d rows", len(out))

    text_cols = [c for c in out.columns if pd.api.types.is_string_dtype(out[c])]
    out[text_cols] = out[text_cols].apply(lambda col: col.str.strip())

    is_question = out[text_cols].apply(lambda col: col.str.match(_QUESTION_TEXT, na=False)).any(axis=1)
    out = out[~is_question]
    logger.info("Dhaka: dropped %d rows with question text", int(is_question.sum()))

    before = len(out)
    out = out.dropna()
    logger.info("Dhaka: dropped %d rows with missing values", before - len(out))

    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates()
        logger.info("Dhaka: dropped %d duplicate rows", before - len(out))

    return out.reset_index(drop=True)


# ODDEA GPA survey
_ODDEA_REDUNDANT_TEXT = [
    "What social media applications are you using? (Select all that apply)",
    "What time of the day do you usually spend time using social media? (Select all that apply)",
    "What type of device(s) do you use regularly for social media? (Select all that apply)",
]

_ODDEA_RENAME = {
    "Current Year of Study": "year_of_study",
    "Latest GPA": "gpa_band",
    "Home Countries": "home_country",
    "Age": "age_group",
    "Gender": "gender",
    "Estimated Family Fortune / Family Status": "family_status",
    "How much time do you spend on social media on average per day?": "daily_usage_time",
}

_ODDEA_APPS = [
    "Facebook", "YouTube", "WhatsApp", "Instagram", "TikTok", "WeChat", "Messenger",
    "Telegram", "LinkedIn", "Snapchat", "Douyin", "Kuaishou", "Weibo", "QQ", "X", "Qzone",
    "Reddit", "Pinterest", "Quora", "Xiaohongshu", "JOSH", "Teams", "Tieba", "Threads",
    "Viber", "imo", "Discord", "Twitch", "Line", "Likee", "Picsart", "Vevo", "Tumblr",
]

_ODDEA_DEVICES = ["Smartphone", "Tablet", "Laptop", "Desktop"]

_ODDEA_TIME_OF_DAY = [
    "Early Morning", "Late Morning", "Early Afternoon", "Late Afternoon",
    "Evening", "Late Night", "After Midnight",
]


def _snake(name: str) -> str:
    return name.lower().replace(" ", "_")


def _oddea_rename_map(columns: pd.Index) -> dict[str, str]:
    mapping = dict(_ODDEA_RENAME)
    mapping.update({app: f"app_{_snake(app)}" for app in _ODDEA_APPS})
    mapping.update({dev: f"device_{_snake(dev)}" for dev in _ODDEA_DEVICES})
    for prefix in _ODDEA_TIME_OF_DAY:
        matches = [c for c in columns if c.startswith(f"{prefix} (")]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one column for time of day '{prefix}', found {matches}")
        mapping[matches[0]] = f"time_{_snake(prefix)}"
    return mapping


def clean_oddea(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the ODDEA GPA survey.

    Steps:
      1. strip extra spaces and normalise spacing around hyphens ("21- 23" -> "21-23")
      2. drop the redundant multi-select text columns
      3. drop constant columns (no information)
      4. rename columns to short snake_case names
      5. drop rows with missing values
    """
    out = df.copy()
    logger.info("ODDEA: start with %d rows x %d columns", *out.shape)

    text_cols = [c for c in out.columns if pd.api.types.is_string_dtype(out[c])]
    out[text_cols] = out[text_cols].apply(
        lambda col: col.str.strip().str.replace(r"\s*-\s*", "-", regex=True)
    )

    out = out.drop(columns=_ODDEA_REDUNDANT_TEXT)

    constant = [c for c in out.columns if out[c].nunique(dropna=True) <= 1]
    out = out.drop(columns=constant)
    logger.info("ODDEA: dropped %d constant columns: %s", len(constant), constant)

    out = out.rename(columns=_oddea_rename_map(out.columns))

    before = len(out)
    out = out.dropna()
    logger.info("ODDEA: dropped %d rows with missing values", before - len(out))

    logger.info("ODDEA: result %d rows x %d columns", *out.shape)
    return out.reset_index(drop=True)