"""Console and file output shared by all analysis scripts.

Tables go to reports/<area>/tables/ and figures to reports/<area>/figures/, where <area> is the
dataset name (for example "oddea").
"""

from pathlib import Path

from src import config


def tables_dir(area: str) -> Path:
    return config.REPORTS_DIR / area / "tables"


def figures_dir(area: str) -> Path:
    return config.REPORTS_DIR / area / "figures"


def save_table(df, name: str, area: str) -> None:
    folder = tables_dir(area)
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=False)
    print(f"  table  -> {folder / f'{name}.csv'}")


def save_figure(fig, name: str, area: str) -> None:
    folder = figures_dir(area)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
    print(f"  figure -> {folder / f'{name}.png'}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")
