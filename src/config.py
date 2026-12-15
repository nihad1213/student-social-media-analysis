"""Project paths and dataset locations."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

# Dhaka productivity survey
DHAKA_CSV = RAW_DIR / "dhaka_productivity_survey" / "Social_Media_Impact_OnStudents.csv"

# ODDEA GPA survey
ODDEA_XLSX = RAW_DIR / "oddea_gpa_survey" / "Data_.xlsx"
ODDEA_SHEET = "Form Responses 1"

# Cleaned datasets
DHAKA_CLEAN_CSV = INTERIM_DIR / "dhaka_clean.csv"
ODDEA_CLEAN_CSV = INTERIM_DIR / "oddea_clean.csv"

# EDA outputs
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", PROJECT_ROOT / "reports"))
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"