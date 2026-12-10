"""Read the raw datasets exactly as they are."""

import pandas as pd
from src import config

def read_dhaka_raw() -> pd.DataFrame:
    """Dhaka dataset read"""
    return pd.read_csv(config.DHAKA_CSV)

def read_oddea_raw() -> pd.DataFrame:
    """ODDEA dataset read"""
    return pd.read_excel(config.ODDEA_XLSX, sheet_name=config.ODDEA_SHEET)
