"""Dhaka: does the effect of daily hours on the reported impact run through the study habits?

Model (ordinary least squares, age group and gender held fixed in every step):
    hours  ->  habits (distraction index)  ->  reported impact
    total effect c   = impact on hours
    direct effect c' = impact on hours with the habits held fixed
    indirect effect  = a x b  (hours -> habits) x (habits -> impact, hours fixed)
    share mediated   = indirect / total
Confidence intervals come from 3000 bootstrap resamples of the students.

Then the same model one habit at a time, the reverse order (habits -> hours -> impact) and the
mean impact by hours inside lower / middle / upper thirds of the habit index.

A mediation model describes one causal story. With one questionnaire and one point in time the
data cannot tell it apart from other stories (for example "students with poor study habits both
spend more hours and report more impact"), so read the numbers as "how much of the link is shared
with the habits", not as proof of a mechanism. Two further cautions: hours has only three levels
while the habit index averages 11 items, so the index is measured more precisely and can "win" the
comparison partly for that reason; and habits and impact are answered by the same person in the
same questionnaire. A share mediated above 100% only means that the direct effect is about zero
(slightly negative).

Run with:  python -m src.dhaka.mediation
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dhaka.data import HABITS, HOURS_NAMES, label, load_frame, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, RAMP3, SURFACE, _title
from src.stats_utils import mean_ci

OUTCOMES = {"AcademicImpact": "Academic impact", "ProductivityImpact": "Productivity impact"}
COVARIATES = ["AgeGroup", "is_female"]
N_BOOT = 3000


def ols(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0][1:]


def effects(x, m, y, cov) -> dict:
    """Path coefficients for x -> m -> y with covariates cov (2-D array)."""
    a = ols(m, np.column_stack([x, cov]))[0]
    b, direct = ols(y, np.column_stack([m, x, cov]))[:2]
    total = ols(y, np.column_stack([x, cov]))[0]
    return {"total": total, "direct": direct, "a": a, "b": b, "indirect": a * b}


def bootstrap(df: pd.DataFrame, x: str, m: str, y: str, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    xv, mv, yv, cv = df[x].to_numpy(float), df[m].to_numpy(float), df[y].to_numpy(float), df[COVARIATES].to_numpy(float)
    point = effects(xv, mv, yv, cv)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(df), len(df))
        boots.append(effects(xv[i], mv[i], yv[i], cv[i]))
    boots = pd.DataFrame(boots)
    lo, hi = boots.quantile(0.025), boots.quantile(0.975)
    out = pd.DataFrame({"effect": list(point), "estimate": list(point.values()), "ci_lo": lo[list(point)].to_numpy(), "ci_hi": hi[list(point)].to_numpy()})
    share = boots.indirect / boots.total
    out.loc[len(out)] = ["share_mediated", point["indirect"] / point["total"], share.quantile(0.025), share.quantile(0.975)]
    return out.assign(x=x, mediator=m, outcome=y)


def main_models(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([bootstrap(df, "SocialMediaHours", "DistractionIndex", o) for o in OUTCOMES], ignore_index=True)


def reverse_models(df: pd.DataFrame) -> pd.DataFrame:
    """Habit index -> hours -> impact: the opposite order. Hours carries almost nothing of the habit effect."""
    return pd.concat([bootstrap(df, "DistractionIndex", "SocialMediaHours", o) for o in OUTCOMES], ignore_index=True)


def per_habit(df: pd.DataFrame, outcome: str = "AcademicImpact") -> pd.DataFrame:
    rows = []
    for h in HABITS:
        t = bootstrap(df, "SocialMediaHours", h, outcome, n_boot=1000).set_index("effect")
        rows.append(
            {
                "habit": h, "label": label(h), "indirect": t.at["indirect", "estimate"], "ci_lo": t.at["indirect", "ci_lo"],
                "ci_hi": t.at["indirect", "ci_hi"], "share_mediated": t.at["share_mediated", "estimate"], "direct": t.at["direct", "estimate"],
            }
        )  # fmt: skip
    return pd.DataFrame(rows).sort_values("indirect", ascending=False, ignore_index=True)


def impact_by_group(df: pd.DataFrame, outcome: str = "AcademicImpact") -> pd.DataFrame:
    third = pd.qcut(df.DistractionIndex.rank(method="first"), 3, labels=["Lower third of habit index", "Middle third", "Upper third"])
    rows = []
    for g in third.cat.categories:
        for h, name in enumerate(HOURS_NAMES):
            v = df.loc[(third == g) & (df.SocialMediaHours == h), outcome]
            m, lo, hi = mean_ci(v) if len(v) > 1 else (float("nan"),) * 3
            rows.append({"habit_group": g, "hours": name, "hours_code": h, "n": len(v), "mean_impact": m, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def plot(main: pd.DataFrame, groups: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.34})
    ax = axes[0]
    names = {"total": "Total effect of hours", "direct": "Direct (habits held fixed)", "indirect": "Indirect (through habits)"}
    ypos, yl = [], []
    y = 0
    for outcome, title in OUTCOMES.items():
        t = main[(main.outcome == outcome) & main.effect.isin(names)].set_index("effect")
        for eff in names:
            r = t.loc[eff]
            color = BLUE if eff == "indirect" else GREY
            ax.hlines(y, r.ci_lo, r.ci_hi, color=color, linewidth=2.4)
            ax.scatter(r.estimate, y, s=52, color=color, edgecolor=SURFACE, zorder=3)
            ypos.append(y)
            yl.append(f"{names[eff]}")
            y += 1
        ax.text(-0.03, y - 3.35, title, fontsize=9.5, color=INK_2, fontweight="bold", ha="left", va="bottom", transform=ax.get_yaxis_transform())
        y += 1.4
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(ypos, yl, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Change in impact (0-3 scale) per step up in daily hours")
    ax.set_title("Most of the hours effect goes through the habits", loc="left", fontsize=10.5, color=INK_2, pad=22)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    for color, (g, d) in zip(RAMP3, groups.groupby("habit_group", sort=False)):
        d = d[d.n >= 8]
        ax.errorbar(d.hours_code, d.mean_impact, yerr=[d.mean_impact - d.ci_lo, d.ci_hi - d.mean_impact], color=color, linewidth=2.2,
                    marker="o", markersize=6.5, markeredgecolor=SURFACE, capsize=3, label=g)  # fmt: skip
    ax.set_xticks(range(3), HOURS_NAMES)
    ax.set_ylabel("Mean reported academic impact (0-3)")
    ax.set_xlim(-0.25, 2.25)
    ax.set_title("At the same habit level, hours add little", loc="left", fontsize=10.5, color=INK_2, pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.3, labelcolor=INK_2, handlelength=1.4, columnspacing=1.0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _title(fig, "How much of the hours effect is really about habits?", "Mediation model with age and gender held fixed; bars and whiskers are 95% bootstrap intervals; groups with fewer than 8 students are not drawn")
    fig.subplots_adjust(top=0.78, left=0.2, right=0.98, bottom=0.14)
    return fig


def main() -> None:
    df = load_frame()
    main_t = main_models(df)
    rev = reverse_models(df)
    habits = per_habit(df)
    groups = impact_by_group(df)

    section("Hours -> habit index -> impact (effects per step up in daily hours)")
    print(main_t.round(3).to_string(index=False))
    section("Reverse story: habit index -> hours -> impact (effects per 1 point of habit index)")
    print(rev.round(3).to_string(index=False))
    section("One habit at a time (academic impact): indirect effect of hours through each habit")
    print(habits.round(3).drop(columns="habit").to_string(index=False))
    section("Mean academic impact by hours inside thirds of the habit index")
    print(groups.round(2).drop(columns="hours_code").to_string(index=False))

    section("Summary")
    for o, name in OUTCOMES.items():
        t = main_t[main_t.outcome == o].set_index("effect")
        print(f"{name}: total {t.at['total', 'estimate']:+.2f} per step of hours; direct {t.at['direct', 'estimate']:+.2f} "
              f"[{t.at['direct', 'ci_lo']:+.2f}, {t.at['direct', 'ci_hi']:+.2f}]; share mediated by habits {100 * t.at['share_mediated', 'estimate']:.0f}% "
              f"[{100 * t.at['share_mediated', 'ci_lo']:.0f}%, {100 * t.at['share_mediated', 'ci_hi']:.0f}%]")  # fmt: skip
    r = rev[rev.outcome == "AcademicImpact"].set_index("effect")
    print(f"Reverse order (habits -> hours -> impact): hours carries {abs(100 * r.at['share_mediated', 'estimate']):.0f}% of the habit effect (about zero). "
          "In both orders hours add nothing once the habits are known; which one comes first cannot be decided from this survey")  # fmt: skip

    save_table(main_t, "mediation_hours_habits")
    save_table(rev, "mediation_reverse")
    save_table(habits, "mediation_per_habit")
    save_table(groups, "impact_by_hours_and_habit_group")
    save_figure(plot(main_t, groups), "mediation")


if __name__ == "__main__":
    main()
