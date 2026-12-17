"""ODDEA: does the time of day a student is on social media go with GPA?

Compares students active in each time slot with those who are not, raw and with home country held
fixed (Myanmar vs other). Also looks at a few combined groups: night users (9 PM - 6 AM), daytime-only
users, and the number of active time slots. Finally it checks whether the late-night difference
holds inside each daily-usage group, to rule out that it is just "more hours".

Note: the questionnaire slots overlap (3-6 PM and 5-9 PM), so they are not exclusive.

Run with:  python -m src.oddea.time_of_day
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.oddea.data import TIME_NAMES, load_oddea, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, SURFACE, _title
from src.stats_utils import (
    fdr,
    newcombe_diff_ci,
    stratified_diff,
    stratified_diff_bootstrap_ci,
    stratified_permutation_p,
)

MIN_GROUP = 10


def compare(df: pd.DataFrame, g: np.ndarray, name: str) -> dict | None:
    n1, n0 = int(g.sum()), int(len(g) - g.sum())
    if n1 < MIN_GROUP or n0 < MIN_GROUP:
        return None
    u, n = df[g == 1], df[g == 0]
    k1, k0 = int(u.high_gpa.sum()), int(n.high_gpa.sum())
    lo, hi = newcombe_diff_ci(k1, n1, k0, n0)
    adj_lo, adj_hi = stratified_diff_bootstrap_ci(df.gpa, g, df.is_myanmar, n_boot=1000)
    return {
        "group": name, "users": n1, "non_users": n0, "pct_myanmar_among_users": 100 * u.is_myanmar.mean(),
        "pct_above_350_users": 100 * u.high_gpa.mean(), "pct_above_350_non_users": 100 * n.high_gpa.mean(),
        "pct_below_300_users": 100 * u.low_gpa.mean(), "pct_below_300_non_users": 100 * n.low_gpa.mean(),
        "diff_above_350_pp": 100 * (k1 / n1 - k0 / n0), "diff_ci_lo": 100 * lo, "diff_ci_hi": 100 * hi,
        "raw_diff_mean_gpa": u.gpa.mean() - n.gpa.mean(),
        "raw_p": stats.mannwhitneyu(u.gpa, n.gpa)[1],
        "adj_diff_mean_gpa": stratified_diff(df.gpa, g, df.is_myanmar), "adj_ci_lo": adj_lo, "adj_ci_hi": adj_hi,
        "adj_p": stratified_permutation_p(df.gpa, g, df.is_myanmar),
    }  # fmt: skip


def slot_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, name in TIME_NAMES.items():
        r = compare(df, df[col].to_numpy(), name)
        if r:
            rows.append(r)
    out = pd.DataFrame(rows)
    out["raw_q"], out["adj_q"] = fdr(out.raw_p), fdr(out.adj_p)
    return out.sort_values("raw_diff_mean_gpa", ascending=False).reset_index(drop=True)


def combined_groups(df: pd.DataFrame) -> pd.DataFrame:
    night = ((df.time_late_night + df.time_after_midnight) > 0).astype(int).to_numpy()
    day_cols = ["time_early_morning", "time_late_morning", "time_early_afternoon", "time_late_afternoon", "time_evening"]
    daytime_only = ((df[day_cols].sum(axis=1) > 0) & (night == 0)).astype(int).to_numpy()
    many = (df.n_time_slots >= 4).astype(int).to_numpy()
    rows = [compare(df, g, name) for g, name in (
        (night, "Night user (9 PM - 6 AM)"), (daytime_only, "Daytime only (no use after 9 PM)"),
        (many, "Active in 4+ time slots"),
    )]  # fmt: skip
    return pd.DataFrame([r for r in rows if r])


def late_night_within_usage(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for usage, sub in df.groupby("daily_usage_time"):
        n1, n0 = int(sub.time_late_night.sum()), int(len(sub) - sub.time_late_night.sum())
        if n1 == 0 or n0 == 0:
            continue
        rows.append(
            {
                "daily_usage_time": usage, "n": len(sub), "late_night_users": n1, "non_users": n0,
                "pct_above_350_late_night": 100 * sub.high_gpa[sub.time_late_night == 1].mean(),
                "pct_above_350_other": 100 * sub.high_gpa[sub.time_late_night == 0].mean(),
            }
        )  # fmt: skip
    out = pd.DataFrame(rows)
    out["diff_pp"] = out.pct_above_350_late_night - out.pct_above_350_other
    return out


def plot(t: pd.DataFrame):
    t = t.sort_values("raw_diff_mean_gpa").reset_index(drop=True)
    y = np.arange(len(t))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.55 * len(t) + 2.2), sharey=True)
    _title(fig, "GPA by the time of day a student is on social media",
           "Left: raw difference. Right: same comparison with home country held fixed. Slots overlap (3-6 PM and 5-9 PM).")  # fmt: skip
    a1.hlines(y, t.pct_above_350_non_users, t.pct_above_350_users, color=GRID, linewidth=2.5, zorder=1)
    a1.scatter(t.pct_above_350_non_users, y, s=36, color=GREY, zorder=2, edgecolor=SURFACE, label="not active then")
    a1.scatter(t.pct_above_350_users, y, s=40, color=BLUE, zorder=3, edgecolor=SURFACE, label="active then")
    a1.set_yticks(y, [f"{a}  (n={u})" for a, u in zip(t.group, t.users)])
    a1.set_xlabel("% of students with GPA above 3.50")
    a1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK_2, fontsize=8.5)
    colors = np.where(t.adj_q < 0.05, BLUE, GREY)
    a2.hlines(y, t.adj_ci_lo, t.adj_ci_hi, color=colors, linewidth=2.2, zorder=2)
    a2.scatter(t.adj_diff_mean_gpa, y, s=36, color=colors, zorder=3, edgecolor=SURFACE)
    a2.axvline(0, color=AXIS, linewidth=1)
    a2.set_xlabel("Difference in average GPA band, active minus not active\n(0-2 scale; line = 95% CI; blue = significant after FDR)")  # fmt: skip
    for ax in (a1, a2):
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(top=1 - 0.95 / fig.get_figheight())
    return fig


def main() -> None:
    df = load_oddea()
    t = slot_table(df)
    combo = combined_groups(df)
    within = late_night_within_usage(df)

    section("ODDEA - GPA by time of day")
    cols = ["group", "users", "pct_myanmar_among_users", "pct_above_350_users", "pct_above_350_non_users",
            "pct_below_300_users", "pct_below_300_non_users", "raw_diff_mean_gpa", "raw_q", "adj_diff_mean_gpa", "adj_q"]  # fmt: skip
    print(t[cols].round(2).to_string(index=False))

    section("Combined groups")
    print(combo[cols[:7] + ["raw_diff_mean_gpa", "raw_p", "adj_diff_mean_gpa", "adj_p"]].round(3).to_string(index=False))

    section("Late-night use (9 PM - 12 AM) inside each daily-usage group")
    print(within.round(1).to_string(index=False))
    both_ok = (within.diff_pp > 0).sum()
    print(f"Late-night users have the higher share of GPA above 3.50 in {both_ok} of {len(within)} usage groups")

    section("Number of active time slots vs GPA")
    rho, p = stats.spearmanr(df.n_time_slots, df.gpa)
    print(f"Spearman rho={rho:.2f}, p={p:.3f}")
    print(df.groupby("n_time_slots").agg(n=("gpa", "size"), pct_above_350=("high_gpa", lambda s: 100 * s.mean())).round(0).to_string())  # fmt: skip

    section("Summary")
    for label, col in (("raw", "raw_q"), ("with home country fixed", "adj_q")):
        sig = t[t[col] < 0.05]
        print(f"Significant after FDR ({label}):", ", ".join(sig.group) or "none")

    save_table(t, "time_slots")
    save_table(combo, "time_combined")
    save_table(within, "late_night_within_usage")
    save_figure(plot(t), "time_of_day")


if __name__ == "__main__":
    main()
