"""Dhaka: who the students are and how they answer.

Part 1: every question as percentages (the whole questionnaire in one table).
Part 2: do daily hours and the most used platform differ by age group and by gender?
        (chi-square statistic with a permutation p-value, because some cells are small, and Cramér's V)
Part 3: figure - hours by age and gender, and which platform each age group names.

Only 6 students answered "Other" for gender, so gender comparisons use Female (150) and Male (213).

Run with:  python -m src.dhaka.profile
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.dhaka.data import AGE_NAMES, EXTENT_NAMES, FREQ_NAMES, HOURS_NAMES, label, load_dhaka, save_figure, save_table, section
from src.encoding import DHAKA_EXTENT_COLUMNS, DHAKA_FREQUENCY_COLUMNS
from src.plots import HEAT, INK, INK_2, RAMP3, SURFACE, _legend, _stack, _title
from src.stats_utils import cramers_v, fdr

PLATFORM_ORDER = ["Facebook", "YouTube", "Instagram", "TikTok", "Snapchat", "Twitter", "LinkedIn", "Others"]


def answer_table(clean: pd.DataFrame, columns: list[str], names: list[str]) -> pd.DataFrame:
    """Percentage of students giving each answer, for the questions in `columns`."""
    rows = []
    for col in columns:
        counts = clean[col].value_counts()
        row = {"question": col, "label": label(col), "n": len(clean)}
        for name in names:
            row[name] = 100 * counts.get(name, 0) / len(clean)
        rows.append(row)
    return pd.DataFrame(rows)


def permutation_chi2(a: pd.Series, b: pd.Series, n_perm: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(chi-square, permutation p, Cramér's V) for two categorical variables."""
    table = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    rng = np.random.default_rng(seed)
    av, bv = a.to_numpy(), b.to_numpy()
    hits = 0
    for _ in range(n_perm):
        t = pd.crosstab(av, rng.permutation(bv))
        hits += stats.chi2_contingency(t, correction=False)[0] >= chi2 - 1e-9
    return float(chi2), (1 + hits) / (n_perm + 1), cramers_v(table)


def association_tests(clean: pd.DataFrame) -> pd.DataFrame:
    mf = clean[clean.Gender.isin(["Female", "Male"])]
    pairs = [
        ("Daily hours", "Age group", clean.SocialMediaHours, clean.AgeGroup),
        ("Daily hours", "Gender (F/M)", mf.SocialMediaHours, mf.Gender),
        ("Most used platform", "Age group", clean.MostUsedPlatform, clean.AgeGroup),
        ("Most used platform", "Gender (F/M)", mf.MostUsedPlatform, mf.Gender),
        ("Uses it while studying", "Age group", clean.UsageDuringStudy, clean.AgeGroup),
        ("Uses it while studying", "Gender (F/M)", mf.UsageDuringStudy, mf.Gender),
        ("Academic impact", "Age group", clean.AcademicImpact, clean.AgeGroup),
        ("Academic impact", "Gender (F/M)", mf.AcademicImpact, mf.Gender),
    ]
    rows = []
    for a_name, b_name, a, b in pairs:
        chi2, p, v = permutation_chi2(a, b)
        rows.append({"variable": a_name, "by": b_name, "n": len(a), "chi2": chi2, "perm_p": p, "cramers_v": v})
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.perm_p)
    return out


def pct_table(clean: pd.DataFrame, col: str, by: str, order: list[str], by_order: list[str]) -> pd.DataFrame:
    t = pd.crosstab(clean[by], clean[col]).reindex(index=by_order, columns=order, fill_value=0)
    return 100 * t.div(t.sum(axis=1), axis=0)


def plot(clean: pd.DataFrame):
    fig = plt.figure(figsize=(12.2, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.08], height_ratios=[3, 2.2], hspace=0.62, wspace=0.55)

    hour_colors = RAMP3
    hours_en = {"Less than 1 hour": 0, "1–3 hours": 1, "More than 3 hours": 2}
    h = clean.assign(hours=clean.SocialMediaHours.map(hours_en).map(dict(enumerate(HOURS_NAMES))))
    h["age"] = h.AgeGroup.str.replace("–", "-")

    ax = fig.add_subplot(gs[0, 0])
    pa = pct_table(h, "hours", "age", HOURS_NAMES, AGE_NAMES)
    _stack(ax, pa.to_numpy(), hour_colors, AGE_NAMES, [f"n={int((h.age == a).sum())}" for a in AGE_NAMES])
    _legend(ax, hour_colors, HOURS_NAMES)
    ax.set_title("Daily hours by age group", loc="left", fontsize=10, color=INK_2, pad=26)

    ax = fig.add_subplot(gs[1, 0])
    mf = h[h.Gender.isin(["Female", "Male"])]
    pg = pct_table(mf, "hours", "Gender", HOURS_NAMES, ["Female", "Male"])
    _stack(ax, pg.to_numpy(), hour_colors, ["Female", "Male"], [f"n={int((mf.Gender == g).sum())}" for g in ("Female", "Male")])
    ax.set_title("Daily hours by gender", loc="left", fontsize=10, color=INK_2, pad=6)

    ax = fig.add_subplot(gs[:, 1])
    t = pct_table(h, "MostUsedPlatform", "age", PLATFORM_ORDER, AGE_NAMES).T
    im = ax.imshow(t.to_numpy(), cmap=HEAT, vmin=0, vmax=70, aspect="auto")
    ax.set_xticks(range(3), [f"{a}\n(n={int((h.age == a).sum())})" for a in AGE_NAMES])
    ax.set_yticks(range(len(PLATFORM_ORDER)), PLATFORM_ORDER)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="#ffffff" if v > 38 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Most used platform (% of each age group)", loc="left", fontsize=10, color=INK_2, pad=34)

    _title(fig, "Who the students are", "Daily hours and the platform they use most, by age group and gender")
    fig.subplots_adjust(top=0.82, left=0.1, right=0.97, bottom=0.05)
    return fig


def main() -> None:
    clean, coded = load_dhaka()
    freq = answer_table(clean, DHAKA_FREQUENCY_COLUMNS, FREQ_NAMES)
    extent = answer_table(clean, DHAKA_EXTENT_COLUMNS, EXTENT_NAMES)
    tests = association_tests(clean)

    section("Dhaka - respondent profile")
    print(f"{len(clean)} students: " + ", ".join(f"{k} {v}" for k, v in clean.Gender.value_counts().items()))
    print("Age:", ", ".join(f"{k} {v}" for k, v in clean.AgeGroup.value_counts().items()))
    print("Daily hours:", ", ".join(f"{k} {v}" for k, v in clean.SocialMediaHours.value_counts().items()))
    print("Most used platform:", ", ".join(f"{k} {v}" for k, v in clean.MostUsedPlatform.value_counts().items()))

    section("Share of each answer (%), frequency questions")
    print(freq.round(1).drop(columns=["question", "n"]).to_string(index=False))
    section("Share of each answer (%), extent questions")
    print(extent.round(1).drop(columns=["question", "n"]).to_string(index=False))

    section("Do hours and platform differ by age and gender?")
    print(tests.round(4).to_string(index=False))

    section("Summary")
    sig = tests[tests.q < 0.05]
    print("Associations that survive FDR: " + (", ".join(f"{a} by {b} (V={v:.2f})" for a, b, v in zip(sig.variable, sig.by, sig.cramers_v)) or "none"))
    over3 = 100 * (coded.SocialMediaHours == 2).mean()
    print(f"{over3:.0f}% use social media more than 3 hours a day; "
          f"{100 * (coded.UsageDuringStudy >= 2).mean():.0f}% use it Often/Always while studying")  # fmt: skip

    save_table(freq, "answer_shares_frequency")
    save_table(extent, "answer_shares_extent")
    save_table(tests, "demographic_associations")
    save_figure(plot(clean), "profile")


if __name__ == "__main__":
    main()
