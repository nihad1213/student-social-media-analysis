"""Dhaka: every question against both outcomes, raw and with hours and age held fixed.

Outcomes: reported AcademicImpact and ProductivityImpact (what students say, not a measured GPA).
Predictors: the 11 study habits, daily hours, age group, gender, "tries to limit usage" and
"more productive without social media".

For each predictor and outcome: Spearman correlation (95% bootstrap CI), and the partial Spearman
correlation with the other background factors fixed (hours and age; for hours only age, for age
only hours). p-values of the partial correlations are corrected with Benjamini-Hochberg (FDR)
inside each outcome.

A second table and figure show how all 17 numeric answers correlate with each other.

Run with:  python -m src.dhaka.screening
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage

from src.dhaka.data import HABITS, label, load_frame, partial_spearman, partial_spearman_ci, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, HEAT, INK, INK_2, SURFACE, _title
from src.stats_utils import fdr, spearman_bootstrap_ci

OUTCOMES = {"AcademicImpact": "Academic impact", "ProductivityImpact": "Productivity impact"}
PREDICTORS = HABITS + ["UsageLimitation", "ProductivityWithoutSM", "SocialMediaHours", "AgeGroup", "is_female"]
LABELS = {"is_female": "Female", "UsageLimitation": "Tries to limit usage"}


def name(col: str) -> str:
    return LABELS.get(col) or label(col)


def controls_for(col: str, df: pd.DataFrame) -> pd.DataFrame:
    """Background factors held fixed for `col` (never the predictor itself)."""
    keep = [c for c in ("SocialMediaHours", "AgeGroup") if c != col]
    return df[keep].reset_index(drop=True)


def screen(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    rows = []
    y = df[outcome].to_numpy()
    for col in PREDICTORS:
        x = df[col].to_numpy()
        rho, p_raw = stats.spearmanr(x, y)
        lo, hi = spearman_bootstrap_ci(x, y)
        c = controls_for(col, df)
        r_adj = partial_spearman(x, y, c)
        a_lo, a_hi = partial_spearman_ci(x, y, c)
        dof = len(df) - 2 - c.shape[1]
        t = r_adj * np.sqrt(dof / (1 - r_adj**2))
        rows.append(
            {
                "outcome": outcome, "predictor": col, "label": name(col), "rho": rho, "rho_ci_lo": lo, "rho_ci_hi": hi,
                "p": p_raw, "partial_rho": r_adj, "partial_ci_lo": a_lo, "partial_ci_hi": a_hi,
                "partial_p": 2 * stats.t.sf(abs(t), dof), "held_fixed": ", ".join(c.columns),
            }
        )
    out = pd.DataFrame(rows)
    out["partial_q"] = fdr(out.partial_p)
    return out.sort_values("partial_rho", ascending=False, ignore_index=True)


def item_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = HABITS + ["UsageLimitation", "ProductivityWithoutSM", "SocialMediaHours", "AgeGroup", "AcademicImpact", "ProductivityImpact"]
    corr = df[cols].corr(method="spearman")
    order = leaves_list(linkage(1 - corr.abs().to_numpy()[np.triu_indices(len(cols), 1)], method="average"))
    return corr.iloc[order, order]


def plot_screen(tables: dict[str, pd.DataFrame]):
    base = tables["AcademicImpact"]
    order = base.sort_values("partial_rho").predictor.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (outcome, t) in zip(axes, tables.items()):
        t = t.set_index("predictor").loc[order].reset_index()
        y = np.arange(len(t))
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.hlines(y, t.partial_ci_lo, t.partial_ci_hi, color=BLUE, linewidth=2.2, zorder=2)
        ax.scatter(t.rho, y, s=34, facecolor=SURFACE, edgecolor=GREY, linewidth=1.6, zorder=3)
        ax.scatter(t.partial_rho, y, s=44, color=BLUE, edgecolor=SURFACE, zorder=4)
        ax.set_xlim(-0.35, 0.85)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(OUTCOMES[outcome], loc="left", fontsize=10.5, color=INK_2, pad=22)
        ax.set_xlabel("Spearman correlation")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(order)), [name(c) for c in order], fontsize=8.8)
    h = [plt.Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=GREY, markeredgewidth=1.6, markersize=6.5, label="Raw"),
         plt.Line2D([0], [0], marker="o", color=BLUE, markersize=6.5, linewidth=2.2, label="Hours and age held fixed (line = 95% CI)")]  # fmt: skip
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.225, 0.905), ncol=2, frameon=False, fontsize=8.8, labelcolor=INK_2)
    _title(fig, "What goes with a stronger reported impact", "Study habits correlate 0.4-0.6 with the reported impact, daily hours about 0.3, gender and age close to zero")
    fig.subplots_adjust(top=0.78, left=0.22, right=0.98, bottom=0.1)
    return fig


def plot_matrix(m: pd.DataFrame):
    n = len(m)
    fig, ax = plt.subplots(figsize=(10.4, 8.6))
    ax.imshow(m.to_numpy(), cmap=HEAT, vmin=-0.2, vmax=0.8)
    for i in range(n):
        for j in range(n):
            v = m.iat[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "-."), ha="center", va="center", fontsize=6.6,
                    color="#ffffff" if v > 0.5 else INK)
    ax.set_xticks(range(n), [name(c) for c in m.columns], rotation=60, ha="left", fontsize=8)
    ax.set_yticks(range(n), [name(c) for c in m.index], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.01, 0.995, "How the answers move together", fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.962, "Spearman correlations, items ordered by similarity: the habits form one tight block", fontsize=9, color=INK_2, va="top")
    fig.subplots_adjust(top=0.78, left=0.22, right=0.99, bottom=0.02)
    return fig


def main() -> None:
    df = load_frame()
    tables = {o: screen(df, o) for o in OUTCOMES}
    matrix = item_matrix(df)

    for outcome, t in tables.items():
        section(f"{OUTCOMES[outcome]}: Spearman correlation, raw and with background factors held fixed")
        show = t[["label", "rho", "rho_ci_lo", "rho_ci_hi", "partial_rho", "partial_ci_lo", "partial_ci_hi", "partial_q"]]
        print(show.round(3).to_string(index=False))

    section("Summary")
    for outcome, t in tables.items():
        habits = t[t.predictor.isin(HABITS)]
        bg = t[t.predictor.isin(["SocialMediaHours", "AgeGroup", "is_female"])]
        print(f"{OUTCOMES[outcome]}: habit correlations range from {habits.rho.min():.2f} to {habits.rho.max():.2f}; "
              f"strongest {habits.iloc[0].label} (partial {habits.iloc[0].partial_rho:.2f}); "
              f"hours {bg[bg.predictor == 'SocialMediaHours'].rho.iloc[0]:.2f} raw, {bg[bg.predictor == 'SocialMediaHours'].partial_rho.iloc[0]:.2f} with age fixed")  # fmt: skip
        keep = t[(t.partial_q < 0.05) & ~t.predictor.isin(HABITS)]
        print("  non-habit predictors that survive FDR: " + (", ".join(f"{a} ({b:+.2f})" for a, b in zip(keep.label, keep.partial_rho)) or "none"))
    mat = matrix.to_numpy()
    off = mat[np.triu_indices(len(mat), 1)]
    h = matrix.loc[[c for c in HABITS if c in matrix.index], [c for c in HABITS if c in matrix.columns]].to_numpy()
    print(f"Habit-to-habit correlations: median {np.median(h[np.triu_indices(len(h), 1)]):.2f}; all 17 items: median {np.median(off):.2f}")

    save_table(pd.concat(tables.values(), ignore_index=True), "screening")
    save_table(matrix.reset_index(names="item"), "item_correlations")
    save_figure(plot_screen(tables), "screening")
    save_figure(plot_matrix(matrix), "item_correlations")


if __name__ == "__main__":
    main()
