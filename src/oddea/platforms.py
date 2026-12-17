"""ODDEA: do users of a given app have different GPA than non-users? (TikTok, Instagram, ...)

For every app with enough users and non-users it reports the share of students with GPA above 3.50
and below 3.00, and the difference in average GPA band (0 = below 3.00, 1 = 3.00-3.50, 2 = above 3.50).
The difference is shown twice: raw, and with home country held fixed (Myanmar vs other), because
Myanmar students have much higher GPA and use different apps.

Run with:  python -m src.oddea.platforms
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.oddea.data import app_name, load_oddea, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK, INK_2, SURFACE, _title
from src.stats_utils import (
    fdr,
    newcombe_diff_ci,
    stratified_diff,
    stratified_diff_bootstrap_ci,
    stratified_permutation_p,
)

MIN_GROUP = 10  # skip apps with fewer than this many users or non-users


def platform_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in [c for c in df.columns if c.startswith("app_")]:
        g = df[col].to_numpy()
        n1, n0 = int(g.sum()), int(len(g) - g.sum())
        if n1 < MIN_GROUP or n0 < MIN_GROUP:
            continue
        u, n = df[g == 1], df[g == 0]
        k1, k0 = int(u.high_gpa.sum()), int(n.high_gpa.sum())
        lo, hi = newcombe_diff_ci(k1, n1, k0, n0)
        raw_p = stats.mannwhitneyu(u.gpa, n.gpa, alternative="two-sided")[1]
        adj = stratified_diff(df.gpa, g, df.is_myanmar)
        adj_lo, adj_hi = stratified_diff_bootstrap_ci(df.gpa, g, df.is_myanmar, n_boot=1000)
        rows.append(
            {
                "app": app_name(col), "users": n1, "non_users": n0,
                "pct_myanmar_among_users": 100 * u.is_myanmar.mean(),
                "pct_above_350_users": 100 * u.high_gpa.mean(), "pct_above_350_non_users": 100 * n.high_gpa.mean(),
                "pct_below_300_users": 100 * u.low_gpa.mean(), "pct_below_300_non_users": 100 * n.low_gpa.mean(),
                "diff_above_350_pp": 100 * (k1 / n1 - k0 / n0), "diff_ci_lo": 100 * lo, "diff_ci_hi": 100 * hi,
                "mean_gpa_users": u.gpa.mean(), "mean_gpa_non_users": n.gpa.mean(),
                "raw_diff_mean_gpa": u.gpa.mean() - n.gpa.mean(), "raw_p": raw_p,
                "adj_diff_mean_gpa": adj, "adj_ci_lo": adj_lo, "adj_ci_hi": adj_hi,
                "adj_p": stratified_permutation_p(df.gpa, g, df.is_myanmar),
            }
        )  # fmt: skip
    out = pd.DataFrame(rows)
    out["raw_q"] = fdr(out.raw_p)
    out["adj_q"] = fdr(out.adj_p)
    return out.sort_values("raw_diff_mean_gpa", ascending=False).reset_index(drop=True)


def plot(t: pd.DataFrame):
    t = t.sort_values("raw_diff_mean_gpa").reset_index(drop=True)
    y = np.arange(len(t))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 0.33 * len(t) + 2.0), sharey=True,
                                 gridspec_kw={"width_ratios": [1.15, 1]})  # fmt: skip
    _title(fig, "Do users of an app have a different GPA than non-users?",
           "Left: raw difference. Right: same comparison with home country (Myanmar vs other) held fixed.", y=0.995)  # fmt: skip

    a1.hlines(y, t.pct_above_350_non_users, t.pct_above_350_users, color=GRID, linewidth=2.5, zorder=1)
    a1.scatter(t.pct_above_350_non_users, y, s=36, color=GREY, zorder=2, edgecolor=SURFACE, label="non-users")
    a1.scatter(t.pct_above_350_users, y, s=40, color=BLUE, zorder=3, edgecolor=SURFACE, label="users")
    a1.set_yticks(y, [f"{a}  (n={u})" for a, u in zip(t.app, t.users)])
    a1.set_xlabel("% of students with GPA above 3.50")
    a1.legend(frameon=False, loc="lower right", labelcolor=INK_2, fontsize=8.5)

    sig = t.adj_q < 0.05
    colors = np.where(sig, BLUE, GREY)
    a2.hlines(y, t.adj_ci_lo, t.adj_ci_hi, color=colors, linewidth=2.2, zorder=2)
    a2.scatter(t.adj_diff_mean_gpa, y, s=36, color=colors, zorder=3, edgecolor=SURFACE)
    a2.axvline(0, color=AXIS, linewidth=1)
    a2.set_xlabel("Difference in average GPA band, users minus non-users\n(0-2 scale; line = 95% CI; blue = significant after FDR)")  # fmt: skip

    for ax in (a1, a2):
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(top=1 - 0.95 / fig.get_figheight())
    return fig


def main() -> None:
    df = load_oddea()
    t = platform_table(df)
    section("ODDEA - GPA by app usage")
    print(f"{len(t)} apps with at least {MIN_GROUP} users and {MIN_GROUP} non-users (n={len(df)} students)")
    cols = ["app", "users", "pct_above_350_users", "pct_above_350_non_users", "pct_below_300_users",
            "pct_below_300_non_users", "raw_diff_mean_gpa", "raw_q", "adj_diff_mean_gpa", "adj_q"]  # fmt: skip
    print(t[cols].round(2).to_string(index=False))

    section("TikTok")
    r = t[t.app == "TikTok"]
    if r.empty:
        print("Not enough TikTok users or non-users.")
    else:
        r = r.iloc[0]
        print(f"TikTok users: {r.users:.0f}, non-users: {r.non_users:.0f}")
        print(f"Above 3.50: {r.pct_above_350_users:.0f}% of users vs {r.pct_above_350_non_users:.0f}% of non-users")
        print(f"Below 3.00: {r.pct_below_300_users:.0f}% of users vs {r.pct_below_300_non_users:.0f}% of non-users")
        print(f"Raw difference in average GPA band {r.raw_diff_mean_gpa:+.2f} (FDR q={r.raw_q:.3f}); "
              f"holding Myanmar fixed {r.adj_diff_mean_gpa:+.2f} [{r.adj_ci_lo:+.2f}, {r.adj_ci_hi:+.2f}] (q={r.adj_q:.3f})")  # fmt: skip

    section("Summary")
    for label, mask in (("raw", t.raw_q < 0.05), ("with home country fixed", t.adj_q < 0.05)):
        names = ", ".join(t.loc[mask, "app"]) or "none"
        print(f"Significant after FDR correction ({label}): {names}")

    save_table(t, "platforms")
    save_figure(plot(t), "platforms")


if __name__ == "__main__":
    main()
