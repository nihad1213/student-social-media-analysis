"""Build the cleaned datasets: read the raw files, clean them, write CSVs to data/interim/.

Run with:  python -m src.make_dataset
"""

import logging

from src import config
from src.cleaning import clean_dhaka, clean_oddea
from src.data_loading import read_dhaka_raw, read_oddea_raw

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config.INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        config.DHAKA_CLEAN_CSV: clean_dhaka(read_dhaka_raw()),
        config.ODDEA_CLEAN_CSV: clean_oddea(read_oddea_raw()),
    }
    for path, df in outputs.items():
        df.to_csv(path, index=False)
        logger.info("Wrote %s (%d rows x %d columns)", path, *df.shape)


if __name__ == "__main__":
    main()