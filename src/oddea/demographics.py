"""ODDEA: GPA by gender, age, year of study, family status, home country and device.

Part 1: GPA distribution for each group, with a Kruskal-Wallis test and Cramér's V.
Part 2: the same factors with home country (Myanmar vs other) held fixed, because Myanmar students
        differ on many of them.
Part 3: how Myanmar and non-Myanmar students differ on everything else (who is being compared).

Run with:  python -m src.oddea.demographics
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats

from src.oddea.data import app_name, load_oddea, save_figure, save_table, section
from src.plots import GPA_LEVELS, INK_2, RAMP3, SURFACE, _stack, _title
from src.stats_utils import cramers_v, fdr

COUNTRY_MIN = 7  # countries with fewer students are grouped as "Other countries"


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    counts = out.home_country.value_counts()
    keep = counts[counts >= COUNTRY_MIN].index
    out["country_group"] = np.where(out.home_country.isin(keep), out.home_country, "Other countries")
    out["year_group"] = out.year_of_study.replace({"4th Year": "4th-5th Year", "5th Year": "4th-5th Year"})
    return out


FACTORS = {
    "gender": ("Gender", ["Female", "Male"]),
    "age_group": ("Age", ["18-20", "21-23", "24 And Above"]),
    "year_group": ("Year of study", ["1st Year", "2nd Year", "3rd Year", "4th-5th Year"]),
    "family_status": ("Family status", ["Lower than 50%", "Richest 25%-50%", "Richest 25%"]),
    "country_group": ("Home country", ["Myanmar", "China", "Thailand", "Cambodia", "Other countries"]),
}


def group_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, (label, order) in FACTORS.items():
        for level in order:
            sub = df[df[col] == level]
            rows.append(
                {
                    "factor": label, "group": level, "n": len(sub), "pct_myanmar": 100 * sub.is_myanmar.mean(),
                    "pct_below_300": 100 * sub.low_gpa.mean(),
                    "pct_300_350": 100 * (sub.gpa == 1).mean(), "pct_above_350": 100 * sub.high_gpa.mean(),
                    "mean_gpa_band": sub.gpa.mean(),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def factor_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, (label, order) in FACTORS.items():
        sub = df[df[col].isin(order)]
        h, p = stats.kruskal(*[sub.gpa[sub[col] == lv] for lv in order])
        v = cramers_v(pd.crosstab(sub[col], sub.gpa_band))
        rows.append({"factor": label, "groups": len(order), "kruskal_H": h, "kruskal_p": p, "cramers_v": v})
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.kruskal_p)
    return out


def partial_spearman(x, y, control) -> tuple[float, float]:
    """Spearman correlation of x and y after removing the mean rank of each `control` group."""
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    c = np.asarray(control)
    for v in np.unique(c):
        m = c == v
        rx[m] -= rx[m].mean()
        ry[m] -= ry[m].mean()
    r = float(np.corrcoef(rx, ry)[0, 1])
    n, k = len(rx), len(np.unique(c))
    t = r * np.sqrt((n - k - 1) / (1 - r**2))
    return r, float(2 * stats.t.sf(abs(t), n - k - 1))


def adjusted_associations(df: pd.DataFrame) -> pd.DataFrame:
    ordinal = {"Age (older = higher)": "age", "Year of study": "year", "Family status (richer = higher)": "family"}
    binary = {"Female": df.is_female, "Uses a tablet": df.device_tablet, "Uses a laptop": df.device_laptop}
    rows = []
    for label, col in ordinal.items():
        rho, p = stats.spearmanr(df[col], df.gpa)
        arho, ap = partial_spearman(df[col], df.gpa, df.is_myanmar)
        rows.append({"factor": label, "raw_rho": rho, "raw_p": p, "adj_rho": arho, "adj_p": ap})
    for label, g in binary.items():
        rho, p = stats.spearmanr(g, df.gpa)
        arho, ap = partial_spearman(g, df.gpa, df.is_myanmar)
        rows.append({"factor": label, "raw_rho": rho, "raw_p": p, "adj_rho": arho, "adj_p": ap})
    out = pd.DataFrame(rows)
    out["raw_q"], out["adj_q"] = fdr(out.raw_p), fdr(out.adj_p)
    return out


def myanmar_profile(df: pd.DataFrame) -> pd.DataFrame:
    """How Myanmar and other students differ (p-values from Fisher / chi-square tests)."""
    rows = []
    m, o = df[df.is_myanmar == 1], df[df.is_myanmar == 0]
    for col, (label, order) in FACTORS.items():
        if col == "country_group":
            continue
        table = pd.crosstab(df.is_myanmar, df[col])
        rows.append({"variable": label, "myanmar": ", ".join(f"{lv} {100 * (m[col] == lv).mean():.0f}%" for lv in order),
                     "others": ", ".join(f"{lv} {100 * (o[col] == lv).mean():.0f}%" for lv in order),
                     "p": stats.chi2_contingency(table)[1]})  # fmt: skip
    rows.append({"variable": "Daily usage (ordinal 0-3)", "myanmar": f"mean {m.usage.mean():.2f}", "others": f"mean {o.usage.mean():.2f}",
                 "p": stats.mannwhitneyu(m.usage, o.usage)[1]})  # fmt: skip
    for col, label in (("n_apps", "Number of apps"), ("n_time_slots", "Number of active time slots")):
        rows.append({"variable": label, "myanmar": f"mean {m[col].mean():.2f}", "others": f"mean {o[col].mean():.2f}",
                     "p": stats.mannwhitneyu(m[col], o[col])[1]})  # fmt: skip
    for col in [c for c in df.columns if c.startswith(("app_", "time_", "device_"))]:
        a, b = int(m[col].sum()), int(o[col].sum())
        if a + b < 10:
            continue
        label = app_name(col) if col.startswith("app_") else col.replace("_", " ")
        rows.append({"variable": f"Uses {label}", "myanmar": f"{100 * a / len(m):.0f}%", "others": f"{100 * b / len(o):.0f}%",
                     "p": stats.fisher_exact([[a, len(m) - a], [b, len(o) - b]])[1]})  # fmt: skip
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.p)
    return out.sort_values("p").reset_index(drop=True)


def plot(groups: pd.DataFrame):
    factors = list(dict.fromkeys(groups.factor))
    heights = [int((groups.factor == f).sum()) for f in factors]
    fig, axes = plt.subplots(len(factors), 1, figsize=(9, 1.0 + 0.62 * sum(heights) + 0.45 * len(factors)),
                             sharex=True, gridspec_kw={"height_ratios": heights, "hspace": 0.6})  # fmt: skip
    for ax, factor in zip(axes, factors):
        sub = groups[groups.factor == factor]
        pct = sub[["pct_below_300", "pct_300_350", "pct_above_350"]].to_numpy()
        _stack(ax, pct, RAMP3, [f"{g}  (n={n})" for g, n in zip(sub.group, sub.n)], min_label=5)
        ax.set_title(factor, loc="left", fontsize=9, color=INK_2, pad=3)
    top = 1 - 1.0 / fig.get_figheight()
    fig.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE, label=n) for c, n in zip(RAMP3, GPA_LEVELS)], ncol=3,
               frameon=False, loc="upper left", bbox_to_anchor=(0.01, top + 0.02), fontsize=8.5, labelcolor=INK_2,
               handlelength=1.2, columnspacing=1.4)  # fmt: skip
    fig.subplots_adjust(top=top - 0.04, left=0.3, right=0.97, bottom=0.05)
    _title(fig, "GPA band by student background", "% of students in each group (158 students)")
    return fig


def main() -> None:
    df = add_groups(load_oddea())
    groups = group_table(df)
    tests = factor_tests(df)
    adjusted = adjusted_associations(df)
    profile = myanmar_profile(df)

    section("ODDEA - GPA by background")
    print(groups.round(1).to_string(index=False))

    section("Overall tests (Kruskal-Wallis across groups)")
    print(tests.round(3).to_string(index=False))

    section("Association with GPA: raw and with home country held fixed")
    print(adjusted.round(3).to_string(index=False))

    section("How Myanmar and other students differ (smallest p first)")
    print(profile.head(15).round(4).to_string(index=False))

    section("Summary")
    sig = tests[tests.q < 0.05].factor.tolist()
    print("Factors with a GPA difference after FDR:", ", ".join(sig) or "none")
    still = adjusted[adjusted.adj_q < 0.05].factor.tolist()
    print("Still significant with home country held fixed:", ", ".join(still) or "none")

    save_table(groups, "demographics_groups")
    save_table(tests, "demographics_tests")
    save_table(adjusted, "demographics_adjusted")
    save_table(profile, "myanmar_profile")
    save_figure(plot(groups), "demographics")


if __name__ == "__main__":
    main()
