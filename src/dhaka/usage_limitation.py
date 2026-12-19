"""Dhaka: "Tries to limit usage" - a habit, or a reaction to problems?

Students who try to limit their social media use also report more academic impact (rho about 0.5).
Two stories fit that:
  * Reverse causation: students who already suffer from it are the ones who start limiting.
  * Just another marker: limiting goes together with heavy, distracting use.

Part 1: who limits? (hours, age, gender, habit index)
Part 2: does limiting still relate to the outcomes when habit index, hours, age and gender are fixed?
        (partial Spearman with bootstrap interval)
Part 3: inside thirds of the habit index, the share with a high academic impact for each level of limiting.
Part 4: does adding limiting to the habit index help predict a high academic impact? (repeated CV AUC)

Run with:  python -m src.dhaka.usage_limitation
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src.dhaka.data import FREQ_NAMES, load_frame, partial_spearman, partial_spearman_ci, save_figure, save_table, section
from src.plots import AXIS, GREY, GRID, INK_2, RAMP3, SURFACE, _title
from src.stats_utils import fdr, spearman_bootstrap_ci, wilson_ci

CONTROLS = ["DistractionIndex", "SocialMediaHours", "AgeGroup", "is_female"]
OUTCOMES = {"AcademicImpact": "Academic impact", "ProductivityImpact": "Productivity impact"}


def who_limits(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, name in [("SocialMediaHours", "Daily hours"), ("DistractionIndex", "Habit index"), ("AgeGroup", "Age group"), ("is_female", "Female")]:
        rho = stats.spearmanr(df[col], df.UsageLimitation)
        lo, hi = spearman_bootstrap_ci(df[col], df.UsageLimitation)
        rows.append({"variable": name, "rho": rho[0], "ci_lo": lo, "ci_hi": hi, "p": rho[1]})
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.p)
    return out


def partial_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, name in OUTCOMES.items():
        raw = stats.spearmanr(df.UsageLimitation, df[col])[0]
        lo0, hi0 = spearman_bootstrap_ci(df.UsageLimitation, df[col])
        ctrl = df[CONTROLS]
        adj = partial_spearman(df.UsageLimitation, df[col], ctrl)
        lo, hi = partial_spearman_ci(df.UsageLimitation, df[col], ctrl)
        rows.append({"outcome": name, "rho_raw": raw, "raw_lo": lo0, "raw_hi": hi0, "rho_adjusted": adj, "adj_lo": lo, "adj_hi": hi})
    return pd.DataFrame(rows)


def by_habit_third(df: pd.DataFrame) -> pd.DataFrame:
    third = pd.qcut(df.DistractionIndex.rank(method="first"), 3, labels=["Lowest third", "Middle third", "Highest third"])
    rows = []
    for t in third.cat.categories:
        s = df[third == t]
        for level in range(4):
            g = s[s.UsageLimitation == level]
            n, k = len(g), int(g.high_academic.sum())
            lo, hi = wilson_ci(k, n) if n else (np.nan, np.nan)
            rows.append({"habit_third": t, "limit_level": FREQ_NAMES[level], "level": level, "n": n, "pct_high_academic": 100 * k / n if n else np.nan, "ci_lo": 100 * lo, "ci_hi": 100 * hi})
        rho = stats.spearmanr(s.UsageLimitation, s.AcademicImpact)[0]
        for r in rows[-4:]:
            r["rho_within_third"] = rho
    return pd.DataFrame(rows)


def incremental_auc(df: pd.DataFrame, n_repeats: int = 20, seed: int = 0) -> pd.DataFrame:
    y = df.high_academic.to_numpy()
    sets = {
        "Hours, age, gender": ["SocialMediaHours", "AgeGroup", "is_female"],
        "Habit index": ["DistractionIndex"],
        "Habit index + limiting": ["DistractionIndex", "UsageLimitation"],
        "Limiting only": ["UsageLimitation"],
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed)
    rows = []
    aucs = {}
    for name, cols in sets.items():
        x = df[cols].to_numpy(dtype=float)
        x = (x - x.mean(0)) / x.std(0)
        per = []
        for r in range(n_repeats):
            pred = np.zeros(len(y))
            for tr, te in list(cv.split(x, y))[r * 5 : (r + 1) * 5]:
                pred[te] = LogisticRegression(alpha=1.0, max_iter=2000).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
            per.append(roc_auc_score(y, pred))
        aucs[name] = np.array(per)
        rows.append({"predictors": name, "auc_mean": np.mean(per), "auc_lo": np.percentile(per, 2.5), "auc_hi": np.percentile(per, 97.5)})
    out = pd.DataFrame(rows)
    out["gain_vs_habit_index"] = out.auc_mean - out.loc[out.predictors == "Habit index", "auc_mean"].iloc[0]
    return out


def plot(who: pd.DataFrame, third: pd.DataFrame, part: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.3})
    ax = axes[0]
    rows = [(f"Who limits: {r.variable}", r.rho, r.ci_lo, r.ci_hi, GREY) for r in who.itertuples()]
    for r in part.itertuples():
        rows.append((f"{r.outcome}: raw", r.rho_raw, r.raw_lo, r.raw_hi, GREY))
        rows.append((f"{r.outcome}: habits, hours, age, gender fixed", r.rho_adjusted, r.adj_lo, r.adj_hi, RAMP3[1]))
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=AXIS, linewidth=1)
    for yi, (name, v, lo, hi, c) in zip(y, rows):
        ax.hlines(yi, lo, hi, color=c, linewidth=2.2)
        ax.scatter([v], [yi], s=44, color=c, edgecolor=SURFACE, zorder=3)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.3)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Spearman correlation with \"tries to limit usage\"")
    ax.set_title("Correlations with limiting", loc="left", fontsize=10.5, color=INK_2, pad=10)

    ax = axes[1]
    for i, t in enumerate(["Lowest third", "Middle third", "Highest third"]):
        s = third[(third.habit_third == t) & (third.n >= 15)]  # tiny groups give meaningless lines
        x = s.level.to_numpy() + (i - 1) * 0.06
        ax.vlines(x, s.ci_lo, s.ci_hi, color=RAMP3[i], linewidth=1.6, alpha=0.8)
        ax.plot(x, s.pct_high_academic, color=RAMP3[i], linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE, label=f"{t} of habit index")
    ax.set_xticks(range(4), FREQ_NAMES)
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("How often the student tries to limit usage")
    ax.set_ylabel("% with high academic impact (Often/Always)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Inside each habit third (groups under 15 left out)", loc="left", fontsize=10.5, color=INK_2, pad=10)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    _title(fig, "Limiting still relates to the impact when the habits are fixed, but only weakly",
           "Left: correlations (blue = habits, hours, age and gender held fixed). Right: share with high academic impact")
    fig.subplots_adjust(top=0.82, left=0.27, right=0.98, bottom=0.12)
    return fig


def main() -> None:
    df = load_frame()
    who = who_limits(df)
    part = partial_table(df)
    third = by_habit_third(df)
    auc = incremental_auc(df)

    section("Dhaka - 'tries to limit usage'")
    print("Answer shares:", (df.UsageLimitation.value_counts(normalize=True).sort_index() * 100).round(0).to_dict())
    section("Who limits?")
    print(who.round(3).to_string(index=False))
    section("Relation to outcomes, raw and adjusted")
    print(part.round(3).to_string(index=False))
    section("High academic impact by limiting level, inside habit thirds")
    print(third.round(1).to_string(index=False))
    section("Prediction of high academic impact (repeated 5-fold CV AUC)")
    print(auc.round(3).to_string(index=False))

    section("Summary")
    a = part.iloc[0]
    print(f"Limiting vs academic impact: rho {a.rho_raw:.2f} raw, {a.rho_adjusted:.2f} [{a.adj_lo:.2f}, {a.adj_hi:.2f}] with habits, hours, age, gender fixed")
    g = auc.set_index("predictors")
    print(f"AUC habit index {g.loc['Habit index','auc_mean']:.3f} -> with limiting {g.loc['Habit index + limiting','auc_mean']:.3f}")
    print("Reading: if the adjusted correlation stays clearly above 0, limiting carries information beyond the habits "
          "(consistent with students reacting to problems they already have); if it shrinks to about 0 it is just another marker of heavy use. "
          "The survey cannot separate the two - it has no time order.")

    save_table(who, "limit_who")
    save_table(part, "limit_outcomes")
    save_table(third, "limit_by_habit_third")
    save_table(auc, "limit_incremental_auc")
    save_figure(plot(who, third, part), "usage_limitation")


if __name__ == "__main__":
    main()
