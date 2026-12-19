"""Dhaka: do age group and gender change how students use social media or how it affects them?

Groups: age (Below 18: 57, 18-24: 220, 25-34: 92) and gender (Female 150, Male 213). The 6 students
who answered "Other" are too few for comparisons and are left out of the gender tests.

Part 1: seven measures by age (trend, Spearman) and by gender (rank-biserial effect, positive =
        women higher), with bootstrap intervals and FDR across all 14 tests.
Part 2: is the age effect still there when hours, gender and the habit index are held fixed?
Part 3: does the link between daily hours and the reported impact differ between age groups
        and between women and men? (Spearman correlation inside every group)
Part 4: figure - share reporting a high academic impact, and the hours-impact link, by group.

Run with:  python -m src.dhaka.demographics
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.dhaka.data import AGE_NAMES, label, load_frame, partial_spearman, partial_spearman_ci, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, ORANGE, SURFACE, _title
from src.stats_utils import fdr, spearman_bootstrap_ci, wilson_ci

MEASURES = ["SocialMediaHours", "UsageDuringStudy", "DistractionIndex", "UsageLimitation", "ProductivityWithoutSM", "AcademicImpact", "ProductivityImpact"]
N_BOOT = 1000


def rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Probability that a random member of a is above one of b, minus the reverse (-1 to +1)."""
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def rank_biserial_ci(a: np.ndarray, b: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = [rank_biserial(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(N_BOOT)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def group_effects(df: pd.DataFrame) -> pd.DataFrame:
    mf = df[df.Gender.isin(["Female", "Male"])]
    rows = []
    for col in MEASURES:
        rho, p = stats.spearmanr(df.AgeGroup, df[col])
        lo, hi = spearman_bootstrap_ci(df.AgeGroup, df[col], n_boot=N_BOOT)
        rows.append({"measure": col, "label": label(col), "factor": "Age (older = higher)", "effect": rho, "ci_lo": lo, "ci_hi": hi, "p": p, "effect_type": "Spearman rho"})
        f, m = mf.loc[mf.Gender == "Female", col].to_numpy(), mf.loc[mf.Gender == "Male", col].to_numpy()
        lo, hi = rank_biserial_ci(f, m)
        rows.append({"measure": col, "label": label(col), "factor": "Gender (female vs male)", "effect": rank_biserial(f, m), "ci_lo": lo, "ci_hi": hi,
                     "p": stats.mannwhitneyu(f, m).pvalue, "effect_type": "rank-biserial"})  # fmt: skip
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.p)
    return out


def adjusted_age(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in ("AcademicImpact", "ProductivityImpact"):
        for name, controls in (("None", []), ("Hours, gender", ["SocialMediaHours", "is_female"]), ("Hours, gender and habit index", ["SocialMediaHours", "is_female", "DistractionIndex"])):
            if controls:
                r = partial_spearman(df.AgeGroup, df[outcome], df[controls].reset_index(drop=True))
                lo, hi = partial_spearman_ci(df.AgeGroup, df[outcome], df[controls].reset_index(drop=True), n_boot=N_BOOT)
            else:
                r = stats.spearmanr(df.AgeGroup, df[outcome])[0]
                lo, hi = spearman_bootstrap_ci(df.AgeGroup, df[outcome], n_boot=N_BOOT)
            rows.append({"outcome": outcome, "held_fixed": name, "rho_age_outcome": r, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def hours_link(df: pd.DataFrame, outcome: str = "AcademicImpact") -> pd.DataFrame:
    groups = [(f"Age {AGE_NAMES[g]}", df[df.AgeGroup == g]) for g in range(3)] + [(g, df[df.Gender == g]) for g in ("Female", "Male")]
    rows = []
    for name, d in groups:
        rho = stats.spearmanr(d.SocialMediaHours, d[outcome])[0]
        lo, hi = spearman_bootstrap_ci(d.SocialMediaHours, d[outcome], n_boot=N_BOOT)
        k = int(d.high_academic.sum())
        w_lo, w_hi = wilson_ci(k, len(d))
        rows.append({"group": name, "n": len(d), "rho_hours_impact": rho, "ci_lo": lo, "ci_hi": hi, "pct_high_academic": 100 * k / len(d),
                     "pct_high_ci_lo": 100 * w_lo, "pct_high_ci_hi": 100 * w_hi, "pct_over_3_hours": 100 * d.heavy.mean(), "mean_index": d.DistractionIndex.mean()})  # fmt: skip
    return pd.DataFrame(rows)


def interaction_p(df: pd.DataFrame, by: str, n_perm: int = 2000, seed: int = 0) -> float:
    """Permutation p-value: is the hours-impact correlation different between the groups of `by`?"""
    d = df[[by, "SocialMediaHours", "AcademicImpact"]].dropna()
    d = d[d[by].isin(d[by].value_counts().index)]

    def spread(frame) -> float:
        r = [stats.spearmanr(g.SocialMediaHours, g.AcademicImpact)[0] for _, g in frame.groupby(by) if len(g) > 10]
        return max(r) - min(r)

    obs = spread(d)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        p = d.copy()
        p[by] = rng.permutation(p[by].to_numpy())
        hits += spread(p) >= obs
    return (1 + hits) / (n_perm + 1)


def plot(link: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.5})
    y = np.arange(len(link))[::-1]
    names = [f"{g} (n={n})" for g, n in zip(link.group, link.n)]
    ax = axes[0]
    ax.hlines(y, link.pct_high_ci_lo, link.pct_high_ci_hi, color=BLUE, linewidth=2.4)
    ax.scatter(link.pct_high_academic, y, s=52, color=BLUE, edgecolor=SURFACE, zorder=3)
    ax.set_yticks(y, names, fontsize=8.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Report Often/Always academic impact (%), 95% interval")
    ax.set_title("Reported impact by group", loc="left", fontsize=10.5, color=INK_2, pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax = axes[1]
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.hlines(y, link.ci_lo, link.ci_hi, color=ORANGE, linewidth=2.4)
    ax.scatter(link.rho_hours_impact, y, s=52, color=ORANGE, edgecolor=SURFACE, zorder=3)
    ax.set_yticks(y, names, fontsize=8.8)
    ax.set_xlim(-0.2, 0.8)
    ax.set_xlabel("Correlation of daily hours with academic impact, 95% interval")
    ax.set_title("Hours-impact link inside each group", loc="left", fontsize=10.5, color=INK_2, pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    _title(fig, "Age and gender matter little; the hours link is steepest under 18", "Share reporting a high academic impact (blue) and the link between hours and impact (orange), by group; intervals are wide")
    fig.subplots_adjust(top=0.8, left=0.2, right=0.98, bottom=0.14)
    return fig


def main() -> None:
    df = load_frame()
    effects = group_effects(df)
    adj = adjusted_age(df)
    link = hours_link(df)
    p_age, p_gender = interaction_p(df, "AgeGroup"), interaction_p(df[df.Gender.isin(["Female", "Male"])], "Gender")

    section("Dhaka - age and gender")
    print(effects[["label", "factor", "effect", "ci_lo", "ci_hi", "q"]].round(3).to_string(index=False))
    section("Age and the reported impact with other factors held fixed")
    print(adj.round(3).to_string(index=False))
    section("Hours-impact link and impact level inside each group")
    print(link.round(2).to_string(index=False))
    print(f"Does the hours-impact correlation differ between age groups? permutation p = {p_age:.3f}; between women and men? p = {p_gender:.3f}")

    section("Summary")
    sig = effects[effects.q < 0.05]
    print("Age or gender effects that survive FDR: " + (", ".join(f"{a} / {b} ({c:+.2f})" for a, b, c in zip(sig.label, sig.factor, sig.effect)) or "none"))
    a = adj[adj.outcome == "AcademicImpact"].set_index("held_fixed")
    print(f"Age vs academic impact: rho {a.at['None', 'rho_age_outcome']:+.2f}; with hours and gender fixed {a.at['Hours, gender', 'rho_age_outcome']:+.2f}; "
          f"also with habits fixed {a.at['Hours, gender and habit index', 'rho_age_outcome']:+.2f} "
          f"[{a.at['Hours, gender and habit index', 'ci_lo']:+.2f}, {a.at['Hours, gender and habit index', 'ci_hi']:+.2f}]")  # fmt: skip
    print(f"Hours-impact correlation ranges from {link.rho_hours_impact.min():.2f} to {link.rho_hours_impact.max():.2f} across the five groups (difference by age p={p_age:.2f}, by gender p={p_gender:.2f})")

    save_table(effects, "demographic_effects")
    save_table(adj, "age_adjusted")
    save_table(link, "hours_link_by_group")
    save_figure(plot(link), "demographics")


if __name__ == "__main__":
    main()
