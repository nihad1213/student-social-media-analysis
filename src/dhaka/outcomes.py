"""Dhaka: do the two reported outcomes - academic impact and productivity impact - say the same thing?

AcademicImpact is answered on a frequency scale (Rarely ... Always) and ProductivityImpact on an
extent scale (Not at all ... Significantly), so the levels are not exactly the same thing.

Part 1: agreement - cross-table, Spearman correlation, weighted kappa, and McNemar's exact test for
        "high on one but not on the other".
Part 2: four groups (high on both / only academic / only productivity / neither) and who is in them.
Part 3: specificity - for every habit, hours and age: correlation with academic impact minus
        correlation with productivity impact (95% bootstrap interval of the difference).

Run with:  python -m src.dhaka.outcomes
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from src.dhaka.data import EXTENT_NAMES, FREQ_NAMES, HABITS, label, load_frame, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, HEAT, INK, INK_2, SURFACE, _title
from src.stats_utils import fdr, spearman_bootstrap_ci

PREDICTORS = HABITS + ["SocialMediaHours", "AgeGroup"]
N_BOOT = 2000


def agreement(df: pd.DataFrame) -> dict:
    a, p = df.AcademicImpact, df.ProductivityImpact
    lo, hi = spearman_bootstrap_ci(a, p)
    only_a = int(((df.high_academic == 1) & (df.high_productivity == 0)).sum())
    only_p = int(((df.high_academic == 0) & (df.high_productivity == 1)).sum())
    return {
        "spearman": stats.spearmanr(a, p)[0], "spearman_ci_lo": lo, "spearman_ci_hi": hi,
        "weighted_kappa": cohen_kappa_score(a, p, weights="quadratic"), "same_level_pct": 100 * (a == p).mean(),
        "within_one_level_pct": 100 * ((a - p).abs() <= 1).mean(), "pct_high_academic": 100 * df.high_academic.mean(),
        "pct_high_productivity": 100 * df.high_productivity.mean(), "only_academic": only_a, "only_productivity": only_p,
        "mcnemar_p": stats.binomtest(only_a, only_a + only_p, 0.5).pvalue,
    }  # fmt: skip


def group_profile(df: pd.DataFrame) -> pd.DataFrame:
    g = np.select(
        [(df.high_academic == 1) & (df.high_productivity == 1), (df.high_academic == 1), (df.high_productivity == 1)],
        ["High on both", "High academic only", "High productivity only"], "High on neither",
    )  # fmt: skip
    d = df.assign(group=g)
    order = ["High on neither", "High academic only", "High productivity only", "High on both"]
    rows = []
    for name in order:
        s = d[d.group == name]
        rows.append({"group": name, "n": len(s), "mean_habit_index": s.DistractionIndex.mean(), "pct_over_3_hours": 100 * s.heavy.mean(),
                     "mean_age_group": s.AgeGroup.mean(), "pct_female": 100 * s.is_female.mean(),
                     "mean_academic_impact": s.AcademicImpact.mean(), "mean_productivity_impact": s.ProductivityImpact.mean()})  # fmt: skip
    return pd.DataFrame(rows)


def specificity(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    a, p = df.AcademicImpact.to_numpy(), df.ProductivityImpact.to_numpy()
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(df), len(df)) for _ in range(N_BOOT)]
    rows = []
    for col in PREDICTORS:
        x = df[col].to_numpy()
        r_a, r_p = stats.spearmanr(x, a)[0], stats.spearmanr(x, p)[0]
        diffs = [stats.spearmanr(x[i], a[i])[0] - stats.spearmanr(x[i], p[i])[0] for i in idx]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        pval = min(1.0, 2 * min(np.mean(np.array(diffs) <= 0), np.mean(np.array(diffs) >= 0)))
        rows.append({"predictor": col, "label": label(col), "rho_academic": r_a, "rho_productivity": r_p, "difference": r_a - r_p, "ci_lo": lo, "ci_hi": hi, "p": pval})
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.p)
    return out.sort_values("difference", ascending=False, ignore_index=True)


def plot(df: pd.DataFrame, spec: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), gridspec_kw={"width_ratios": [0.9, 1.15], "wspace": 0.75})
    ax = axes[0]
    t = pd.crosstab(df.AcademicImpact, df.ProductivityImpact).reindex(index=range(4), columns=range(4), fill_value=0)
    ax.imshow(t.to_numpy(), cmap=HEAT, vmin=0, vmax=65, aspect="equal")
    for i in range(4):
        for j in range(4):
            v = t.iat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=11, color="#ffffff" if v > 35 else INK)
    ax.set_xticks(range(4), EXTENT_NAMES, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticks(range(4), FREQ_NAMES, fontsize=8.5)
    ax.set_xlabel("Productivity impact (how much)")
    ax.set_ylabel("Academic impact (how often)")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    for lab in ax.get_xticklabels():
        lab.set_ha("left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Students per combination of answers", loc="left", fontsize=10.5, color=INK_2, pad=48)

    ax = axes[1]
    s = spec.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(s))
    colors = np.where((s.ci_lo > 0) | (s.ci_hi < 0), BLUE, GREY)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.hlines(y, s.ci_lo, s.ci_hi, color=colors, linewidth=2.2)
    ax.scatter(s.difference, y, s=44, color=colors, edgecolor=SURFACE, zorder=3)
    ax.set_yticks(y, [label(c) if c not in ("SocialMediaHours", "AgeGroup") else {"SocialMediaHours": "Daily hours", "AgeGroup": "Age group"}[c] for c in s.predictor], fontsize=8.5)
    ax.set_xlabel("Correlation with academic impact minus with productivity impact")
    ax.set_title("Which habits point more to one outcome", loc="left", fontsize=10.5, color=INK_2, pad=48)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.text(0.99, 1.02, "more academic →", transform=ax.transAxes, ha="right", fontsize=8.4, color=INK_2)
    ax.text(0.0, 1.02, "← more productivity", transform=ax.transAxes, ha="left", fontsize=8.4, color=INK_2)
    _title(fig, "The two outcomes agree only partly", "Blue = the habit relates to one outcome clearly more than to the other (95% bootstrap interval excludes 0)")
    fig.subplots_adjust(top=0.72, left=0.12, right=0.98, bottom=0.12)
    return fig


def main() -> None:
    df = load_frame()
    ag = agreement(df)
    groups = group_profile(df)
    spec = specificity(df)
    table = pd.crosstab(df.AcademicImpact, df.ProductivityImpact)

    section("Dhaka - academic vs productivity impact")
    print("Cross-table (rows: academic impact 0-3, columns: productivity impact 0-3)")
    print(table.to_string())
    print(pd.Series(ag).round(3).to_string())
    section("Four groups")
    print(groups.round(2).to_string(index=False))
    section("Correlation with academic minus with productivity impact")
    print(spec[["label", "rho_academic", "rho_productivity", "difference", "ci_lo", "ci_hi", "q"]].round(3).to_string(index=False))

    section("Summary")
    print(f"Spearman {ag['spearman']:.2f} [{ag['spearman_ci_lo']:.2f}, {ag['spearman_ci_hi']:.2f}], weighted kappa {ag['weighted_kappa']:.2f}; "
          f"same level for {ag['same_level_pct']:.0f}% of students, within one level for {ag['within_one_level_pct']:.0f}%")  # fmt: skip
    print(f"{ag['pct_high_productivity']:.0f}% report a high productivity impact vs {ag['pct_high_academic']:.0f}% a high academic impact; "
          f"{ag['only_productivity']} students are high only on productivity, {ag['only_academic']} only on academic (McNemar p={ag['mcnemar_p']:.4f})")  # fmt: skip
    sig = spec[(spec.ci_lo > 0) | (spec.ci_hi < 0)]
    print("Predictors that relate clearly more to one outcome: " + (", ".join(f"{a} ({b:+.2f})" for a, b in zip(sig.label, sig.difference)) or "none"))
    print(f"Largest absolute difference: {spec.difference.abs().max():.2f} ({spec.loc[spec.difference.abs().idxmax(), 'label']})")

    save_table(pd.Series(ag).rename("value").rename_axis("metric").reset_index(), "outcome_agreement")
    save_table(table.reset_index(), "outcome_crosstab")
    save_table(groups, "outcome_groups")
    save_table(spec, "outcome_specificity")
    save_figure(plot(df, spec), "outcomes")


if __name__ == "__main__":
    main()
