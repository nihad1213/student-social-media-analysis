"""ODDEA: screen every variable against GPA, and against the risk of a GPA below 3.00.

Part 1 (GPA band): for each variable (apps, time slots, devices, counts, background) the Spearman
        correlation with the 3-level GPA band, raw and with home country held fixed (partial Spearman),
        with a bootstrap CI and a false-discovery-rate correction across all variables.
Part 2 (risk of GPA below 3.00, 24 students): share of low-GPA students among users vs non-users,
        Fisher exact test and an odds ratio.

Run with:  python -m src.oddea.screening
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.oddea.data import binary_feature_columns, feature_label, load_oddea, save_figure, save_table, section
from src.oddea.demographics import partial_spearman
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, ORANGE, SURFACE, _title
from src.stats_utils import fdr

ORDINAL = ["usage", "n_apps", "n_time_slots", "n_devices", "age", "year", "family"]
BACKGROUND_BINARY = ["is_female", "is_myanmar"]


def candidate_columns(df: pd.DataFrame) -> list[str]:
    return ORDINAL + BACKGROUND_BINARY + binary_feature_columns(df)


def gpa_screen(df: pd.DataFrame, n_boot: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for col in candidate_columns(df):
        x, y, m = df[col].to_numpy(), df.gpa.to_numpy(), df.is_myanmar.to_numpy()
        rho, p = stats.spearmanr(x, y)
        if col == "is_myanmar":
            arho, ap, boots = np.nan, np.nan, None
        else:
            arho, ap = partial_spearman(x, y, m)
            idx = rng.integers(0, len(df), (n_boot, len(df)))
            boots = [partial_spearman(x[i], y[i], m[i])[0] for i in idx if len(np.unique(x[i])) > 1 and len(np.unique(m[i])) > 1]
        rows.append({"feature": col, "label": feature_label(col), "type": "count/ordinal" if col in ORDINAL else "yes/no",
                     "n_yes": int(df[col].sum()) if col not in ORDINAL else None, "rho": rho, "p": p, "partial_rho": arho,
                     "partial_p": ap, "partial_ci_lo": np.percentile(boots, 2.5) if boots else np.nan,
                     "partial_ci_hi": np.percentile(boots, 97.5) if boots else np.nan})  # fmt: skip
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.p)
    mask = out.partial_p.notna()
    out.loc[mask, "partial_q"] = fdr(out.loc[mask, "partial_p"])
    return out.sort_values("rho", key=abs, ascending=False).reset_index(drop=True)


def low_gpa_screen(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in BACKGROUND_BINARY + binary_feature_columns(df):
        u, n = df[df[col] == 1], df[df[col] == 0]
        a, b, c, d = int(u.low_gpa.sum()), len(u) - int(u.low_gpa.sum()), int(n.low_gpa.sum()), len(n) - int(n.low_gpa.sum())
        odds = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
        rows.append({"feature": col, "label": feature_label(col), "n_yes": len(u), "pct_low_yes": 100 * a / len(u),
                     "pct_low_no": 100 * c / len(n), "odds_ratio": odds, "p": stats.fisher_exact([[a, b], [c, d]])[1]})  # fmt: skip
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.p)
    return out.sort_values("p").reset_index(drop=True)


def plot(gpa: pd.DataFrame):
    t = gpa.head(22).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(t) + 2.2))
    ax.axvline(0, color=AXIS, linewidth=1)
    has = t.partial_rho.notna()
    ax.hlines(y[has], t.partial_ci_lo[has], t.partial_ci_hi[has], color=GREY, linewidth=2.0, zorder=1)
    ax.scatter(t.rho, y, s=46, color=BLUE, edgecolor=SURFACE, zorder=3, label="raw correlation with GPA band")
    ax.scatter(t.partial_rho[has], y[has], s=46, color=ORANGE, edgecolor=SURFACE, zorder=4, label="with home country held fixed (line = 95% CI)")
    ax.set_yticks(y, [f"{l}{' *' if q < 0.05 else ''}" for l, q in zip(t.label, t.q)])
    ax.set_xlabel("Spearman correlation with GPA band     (* = significant after FDR correction, raw)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, labelcolor=INK_2, fontsize=8.5)
    _title(fig, "Every variable against GPA: the 22 strongest", "Most raw associations shrink once home country is held fixed")
    fig.subplots_adjust(top=1 - 1.25 / fig.get_figheight(), left=0.3)
    return fig


def main() -> None:
    df = load_oddea()
    gpa = gpa_screen(df)
    low = low_gpa_screen(df)

    section("Screening: every variable vs GPA band")
    print(f"{len(gpa)} variables tested (n={len(df)})")
    cols = ["label", "n_yes", "rho", "q", "partial_rho", "partial_q"]
    print(gpa[cols].head(20).round(3).to_string(index=False))

    section("Screening: risk of GPA below 3.00")
    print(f"{int(df.low_gpa.sum())} students below 3.00 out of {len(df)}")
    print(low.head(10).round(3).to_string(index=False))

    section("Summary")
    for label, col in (("raw", "q"), ("with home country fixed", "partial_q")):
        sig = gpa[gpa[col] < 0.05]
        print(f"GPA band, significant after FDR ({label}): {', '.join(sig.label) or 'none'}")
    sig = low[low.q < 0.05]
    print(f"Below 3.00, significant after FDR: {', '.join(sig.label) or 'none'}")
    print(f"Smallest FDR-corrected p for the low-GPA screen: {low.q.min():.3f} ({low.label.iloc[low.q.argmin()]})")

    save_table(gpa, "screening_gpa_band")
    save_table(low, "screening_low_gpa")
    save_figure(plot(gpa), "screening")


if __name__ == "__main__":
    main()
