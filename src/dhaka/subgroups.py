"""Dhaka: how does the risk of a high reported impact depend on hours, age and gender together?

"High" = answer Often/Always (academic) or Moderately/Significantly (productivity).

Part 1: share with a high impact in every hours x age and hours x gender cell (95% Wilson intervals).
        Cells with fewer than 15 students are marked, not hidden - the numbers are in the table.
Part 2: risk difference "more than 3 hours" minus "less than 1 hour" inside every age group and gender
        (95% Newcombe interval), for both outcomes. Group "Other" gender (6 students) is left out.
Part 3: is the hours gap different between groups? (permutation test on the difference of risk differences)

Run with:  python -m src.dhaka.subgroups
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dhaka.data import AGE_NAMES, HOURS_NAMES, load_frame, save_figure, save_table, section
from src.plots import AXIS, GRID, INK_2, RAMP3, SURFACE, _title
from src.stats_utils import newcombe_diff_ci, wilson_ci

OUTCOMES = {"high_academic": "Academic impact", "high_productivity": "Productivity impact"}
MIN_CELL = 15


def groupings(df: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """(dimension, group name, rows) for every age group and for Female / Male."""
    out = [("Age", AGE_NAMES[i], df[df.AgeGroup == i]) for i in range(3)]
    out += [("Gender", g, df[df.Gender == g]) for g in ("Female", "Male")]
    return out


def cell_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dim, name, s in groupings(df):
        for h in range(3):
            c = s[s.SocialMediaHours == h]
            for col, outcome in OUTCOMES.items():
                n, k = len(c), int(c[col].sum())
                lo, hi = wilson_ci(k, n)
                rows.append({"dimension": dim, "group": name, "hours": HOURS_NAMES[h], "hours_level": h, "outcome": outcome, "n": n,
                             "pct_high": 100 * k / n, "ci_lo": 100 * lo, "ci_hi": 100 * hi, "small_cell": n < MIN_CELL})  # fmt: skip
    return pd.DataFrame(rows)


def _risk_diff(s: pd.DataFrame, col: str) -> tuple[float, float, float, int, int]:
    a, b = s[s.SocialMediaHours == 2][col], s[s.SocialMediaHours == 0][col]
    k1, n1, k2, n2 = int(a.sum()), len(a), int(b.sum()), len(b)
    lo, hi = newcombe_diff_ci(k1, n1, k2, n2)
    return 100 * (k1 / n1 - k2 / n2), 100 * lo, 100 * hi, n1, n2


def risk_differences(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sets = [("All", "All students", df)] + groupings(df)
    for dim, name, s in sets:
        for col, outcome in OUTCOMES.items():
            d, lo, hi, n_heavy, n_light = _risk_diff(s, col)
            rows.append({"dimension": dim, "group": name, "outcome": outcome, "risk_diff_pct_points": d, "ci_lo": lo, "ci_hi": hi, "n_over_3h": n_heavy, "n_under_1h": n_light})  # fmt: skip
    return pd.DataFrame(rows)


def difference_tests(df: pd.DataFrame, n_perm: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Permutation test: is the heavy-minus-light gap different between two groups of one dimension?"""
    rng = np.random.default_rng(seed)
    pairs = [("Age", AGE_NAMES[0], AGE_NAMES[1], "AgeGroup", 0, 1), ("Age", AGE_NAMES[1], AGE_NAMES[2], "AgeGroup", 1, 2),
             ("Age", AGE_NAMES[0], AGE_NAMES[2], "AgeGroup", 0, 2), ("Gender", "Female", "Male", "Gender", "Female", "Male")]  # fmt: skip
    rows = []
    for dim, na, nb, col, va, vb in pairs:
        sub = df[df[col].isin([va, vb])].reset_index(drop=True)
        for hcol, outcome in OUTCOMES.items():
            def gap(frame, labels):
                vals = []
                for v in (va, vb):
                    f = frame[labels == v]
                    vals.append(f[f.SocialMediaHours == 2][hcol].mean() - f[f.SocialMediaHours == 0][hcol].mean())
                return vals[0] - vals[1]

            labels = sub[col].to_numpy()
            obs = gap(sub, labels)
            perm = np.array([gap(sub, rng.permutation(labels)) for _ in range(n_perm)])
            p = (1 + (np.abs(perm) >= abs(obs) - 1e-12).sum()) / (n_perm + 1)
            rows.append({"dimension": dim, "group_a": na, "group_b": nb, "outcome": outcome, "gap_a_minus_gap_b_pct_points": 100 * obs, "p": p})  # fmt: skip
    return pd.DataFrame(rows)


def plot(cells: pd.DataFrame, diffs: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.42})
    ax = axes[0]
    c = cells[cells.outcome == "Academic impact"].reset_index(drop=True)
    groups = list(dict.fromkeys(c.group))
    y0 = np.arange(len(groups))[::-1]
    for h in range(3):
        for yi, g in zip(y0, groups):
            r = c[(c.group == g) & (c.hours_level == h)].iloc[0]
            yy = yi + (1 - h) * 0.2
            alpha = 0.45 if r.small_cell else 1.0
            ax.hlines(yy, r.ci_lo, r.ci_hi, color=RAMP3[h], linewidth=2, alpha=alpha)
            ax.scatter([r.pct_high], [yy], s=40, color=RAMP3[h], edgecolor=SURFACE, zorder=3, alpha=alpha,
                       label=HOURS_NAMES[h] if yi == y0[0] else None)  # fmt: skip
            ax.text(101, yy, f"n={r.n}", va="center", fontsize=7.2, color=INK_2)
    ax.set_yticks(y0, groups, fontsize=9)
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.axhline(2.5, color=GRID, linewidth=1)
    ax.set_xlabel("% with high academic impact (95% Wilson interval)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, columnspacing=1.2, handletextpad=0.2)
    ax.set_title("Risk by hours inside each group (faded: under 15 students)", loc="left", fontsize=10.5, color=INK_2, pad=26)

    ax = axes[1]
    d = diffs[diffs.outcome == "Academic impact"].reset_index(drop=True)
    d2 = diffs[diffs.outcome == "Productivity impact"].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    ax.axvline(0, color=AXIS, linewidth=1)
    for off, frame, color, name in [(0.14, d, RAMP3[1], "Academic"), (-0.14, d2, "#f47230", "Productivity")]:
        ax.hlines(y + off, frame.ci_lo, frame.ci_hi, color=color, linewidth=2)
        ax.scatter(frame.risk_diff_pct_points, y + off, s=38, color=color, edgecolor=SURFACE, zorder=3, label=name)
    ax.set_yticks(y, d.group, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Percentage points: more than 3 h minus less than 1 h (95% interval)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("How much higher is the risk for heavy users?", loc="left", fontsize=10.5, color=INK_2, pad=26)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    _title(fig, "Heavy users report a high impact more often in every group; for ages 25-34 the gap is uncertain",
           "Cells are small (13-123 students), so intervals are wide. Gender group 'Other' (6 students) is left out")  # fmt: skip
    fig.subplots_adjust(top=0.80, left=0.1, right=0.98, bottom=0.13)
    return fig


def main() -> None:
    df = load_frame()
    cells = cell_table(df)
    diffs = risk_differences(df)
    tests = difference_tests(df)

    section("Dhaka - hours x age x gender")
    print("Students per hours x age cell:")
    print(pd.crosstab(df.AgeGroup.map(dict(enumerate(AGE_NAMES))), df.SocialMediaHours.map(dict(enumerate(HOURS_NAMES)))).to_string())
    section("% with high academic impact")
    a = cells[cells.outcome == "Academic impact"]
    print(a.pivot_table(index=["dimension", "group"], columns="hours_level", values="pct_high").round(0).to_string())
    section("Risk difference: more than 3 h minus less than 1 h (percentage points)")
    print(diffs.round(1).to_string(index=False))
    section("Is the gap different between groups?")
    print(tests.round(3).to_string(index=False))

    section("Summary")
    al = diffs[(diffs.group == "All students") & (diffs.outcome == "Academic impact")].iloc[0]
    print(f"All students: heavy users are {al.risk_diff_pct_points:.0f} points more likely to report a high academic impact "
          f"[{al.ci_lo:.0f}, {al.ci_hi:.0f}]")  # fmt: skip
    ac = diffs[(diffs.dimension != "All") & (diffs.outcome == "Academic impact")]
    print("Groups where the interval excludes 0: " + (", ".join(ac[(ac.ci_lo > 0) | (ac.ci_hi < 0)].group) or "none"))
    print("Note: 8 comparisons of gaps between groups, so one p below 0.05 is weak evidence; the earlier slope comparison by gender gave p=0.12.")
    print("Groups with a gap that differs from another group at p<0.05: "
          + (", ".join(f"{r.group_a} vs {r.group_b} ({r.outcome})" for r in tests[tests.p < 0.05].itertuples()) or "none"))

    save_table(cells, "subgroup_cells")
    save_table(diffs, "subgroup_risk_differences")
    save_table(tests, "subgroup_gap_tests")
    save_figure(plot(cells, diffs), "subgroups")


if __name__ == "__main__":
    main()