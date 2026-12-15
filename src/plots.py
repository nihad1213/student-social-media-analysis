"""Figures for the EDA. Each function takes result tables and saves one PNG.

Colours: one validated palette (blue / orange categorical slots, a one-hue blue ramp for ordered
levels, grey for de-emphasis), light surface, text always in neutral ink.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from src import encoding as enc

INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
RAMP4 = ["#84b9f3", "#519ced", "#257de0", "#1757ac"]
RAMP3 = ["#84b9f3", "#257de0", "#0f4a96"]
HEAT = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

FREQ_LEVELS = list(enc.FREQUENCY)
EXTENT_LEVELS = list(enc.EXTENT)
GPA_LEVELS = list(enc.GPA)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": AXIS, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False,
    }
)


# helpers
def _title(fig, main: str, sub: str | None = None, y: float = 0.995) -> None:
    fig.text(0.01, y, main, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, y - 0.30 / fig.get_figheight(), sub, ha="left", va="top", fontsize=9, color=INK_2)


def _hgrid(ax) -> None:
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def _legend(ax, colors, names, ncol=None, title=None) -> None:
    handles = [Patch(facecolor=c, edgecolor=SURFACE, label=n) for c, n in zip(colors, names)]
    ax.legend(handles=handles, ncol=ncol or len(names), frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=8.5, labelcolor=INK_2, handlelength=1.2,
              columnspacing=1.4, title=title, alignment="left")


def _stack(ax, pct: np.ndarray, colors, row_labels, n_labels=None, min_label=6) -> None:
    """Horizontal 100% stacked bars; pct has one row per bar and one column per level."""
    ypos = np.arange(len(pct))
    left = np.zeros(len(pct))
    for j in range(pct.shape[1]):
        ax.barh(ypos, pct[:, j], left=left, color=colors[j], edgecolor=SURFACE, linewidth=1.4, height=0.72)
        text_color = INK if colors[j] in ("#84b9f3", "#519ced") else "#ffffff"
        for i, v in enumerate(pct[:, j]):
            if v >= min_label:
                ax.text(left[i] + v / 2, ypos[i], f"{v:.0f}", ha="center", va="center", fontsize=8, color=text_color)
        left += pct[:, j]
    ax.set_yticks(ypos, row_labels)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    _hgrid(ax)
    if n_labels is not None:
        for i, n in enumerate(n_labels):
            ax.text(101.5, ypos[i], n, ha="left", va="center", fontsize=8, color=INK_2)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# Dhaka
def dhaka_item_distribution(items: pd.DataFrame, n: int, path: Path) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 8.6), gridspec_kw={"height_ratios": [10, 5], "hspace": 0.32})
    for ax, scale, levels, colors in (
        (axes[0], "frequency", FREQ_LEVELS, RAMP4),
        (axes[1], "extent", EXTENT_LEVELS, RAMP4),
    ):
        sub = items[items["scale"] == scale].sort_values("pct_top2", ascending=False)
        _stack(ax, sub[[f"pct_{i}" for i in range(4)]].to_numpy(), colors, sub["label"].tolist())
        _legend(ax, colors, levels)
    _title(fig, "How students answered the 15 survey items", f"% of {n} students per answer; darker = more frequent / stronger", y=1.03)
    return _save(fig, path)


def dhaka_associations(corr: pd.DataFrame, path: Path) -> Path:
    order = (
        corr[corr["target"] == "AcademicImpact"].sort_values("rho", ascending=True)["feature"].tolist()
    )
    for f in corr["feature"].unique():
        if f not in order:
            order.insert(0, f)
    labels = {f: corr.loc[corr["feature"] == f, "label"].iloc[0] for f in order}
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, target, name in zip(axes, enc.DHAKA_TARGETS, ["Academic performance impact", "Productivity impact"]):
        sub = corr[corr["target"] == target].set_index("feature").reindex(order)
        y = np.arange(len(order))
        ax.barh(y, sub["rho"].fillna(0), color=BLUE, height=0.66)
        for yi, (rho, q) in enumerate(zip(sub["rho"], sub["q"])):
            if pd.isna(rho):
                ax.text(0.01, yi, "(the outcome itself)", va="center", fontsize=8, color=INK_2, style="italic")
                continue
            star = "" if q < 0.05 else "  (n.s.)"
            ax.text(max(rho, 0) + 0.012, yi, f"{rho:.2f}{star}", va="center", ha="left", fontsize=8, color=INK)
        ax.set_yticks(y, [labels[f] for f in order])
        ax.set_xlim(-0.2, 0.85)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_title(name, loc="left", fontsize=10, color=INK_2, pad=6)
        ax.set_xlabel("Spearman correlation (ρ)")
        _hgrid(ax)
    _title(fig, "What goes together with the perceived impact of social media", "Spearman ρ with each outcome; n.s. = not significant after FDR correction", y=1.03)
    return _save(fig, path)


def dhaka_hours_vs_impact(table: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), gridspec_kw={"hspace": 0.55})
    spec = (("AcademicImpact", FREQ_LEVELS, "How often does social media affect your academic performance?"),
            ("ProductivityImpact", EXTENT_LEVELS, "To what extent does it affect your academic productivity?"))
    for ax, (outcome, levels, question) in zip(axes, spec):
        sub = table[table["outcome"] == outcome].set_index("SocialMediaHours").reindex(list(enc.DHAKA_HOURS))
        _stack(ax, sub[[f"pct_{i}" for i in range(4)]].to_numpy(), RAMP4,
               [f"{h}" for h in sub.index], [f"n={int(v)}" for v in sub["n"]], min_label=4)
        _legend(ax, RAMP4, levels)
        ax.set_title(question, loc="left", fontsize=9, color=INK_2, pad=28)
    _title(fig, "The more hours online, the stronger the reported impact", "Answers by daily time on social media (% within each hours group)", y=1.06)
    return _save(fig, path)


def dhaka_heatmap(matrix: pd.DataFrame, order_by: pd.Series, path: Path) -> Path:
    cols = [c for c in matrix.columns if c not in ("variable", "AgeGroup")]
    cols = sorted(cols, key=lambda c: -order_by.get(c, 1.0))
    m = matrix.set_index("variable").loc[cols, cols]
    fig, ax = plt.subplots(figsize=(9.8, 8.4))
    im = ax.imshow(m.to_numpy(), cmap=HEAT, vmin=0, vmax=1)
    names = [enc.DHAKA_LABELS[c] for c in cols]
    ax.set_xticks(range(len(cols)), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), names, fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = m.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3,
                    color="#ffffff" if v >= 0.55 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Spearman ρ", color=INK_2)
    cbar.outline.set_visible(False)
    _title(fig, "The survey items move together", "Spearman correlation between all survey items (369 students)", y=0.985)
    return _save(fig, path)


def dhaka_index_by_group(means: pd.DataFrame, overall: float, path: Path) -> Path:
    order = [("SocialMediaHours", "Daily hours", list(enc.DHAKA_HOURS)),
             ("AgeGroup", "Age group", list(enc.DHAKA_AGE)),
             ("Gender", "Gender", ["Female", "Male"]),
             ("MostUsedPlatform", "Most used platform", None)]
    rows, y, ticks, headers = [], 0.0, [], []
    for var, header, levels in order:
        sub = means[(means["variable"] == var) & (~means["small_group"])]
        sub = sub.set_index("level").loc[levels] if levels else sub.sort_values("mean_distraction_index").set_index("level")
        headers.append((y, header))
        y += 1
        for level, r in sub.iterrows():
            rows.append((y, r))
            ticks.append((y, f"{level}  (n={int(r['n'])})"))
            y += 1
        y += 0.7
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    ax.axvline(overall, color=AXIS, linestyle="--", linewidth=1)
    ax.text(overall, -0.9, f"overall {overall:.2f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    for yi, r in rows:
        ax.plot([r["index_ci_lo"], r["index_ci_hi"]], [yi, yi], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(r["mean_distraction_index"], yi, "o", color=BLUE, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    for yh, header in headers:
        ax.text(-0.02, yh, header, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9, fontweight="bold", color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 2.5)
    ax.set_xlabel("Mean distraction index, 0 = never … 3 = always (dot = mean, line = 95% CI)")
    _hgrid(ax)
    _title(fig, "Distraction index by group", "Groups with fewer than 10 students are left out", y=0.985)
    fig.subplots_adjust(top=0.9, left=0.3)
    return _save(fig, path)


def dhaka_duplicates(hist: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(hist))
    ax.bar(x, hist["observed_patterns"], color=BLUE, width=0.62)
    ax.plot(x, hist["expected_if_random_resampling"], "D", color=ORANGE, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.2)
    for xi, v in zip(x, hist["observed_patterns"]):
        ax.text(xi, 1.2, f"{int(v)}", ha="center", va="bottom", fontsize=8.5, color="#ffffff")
    ax.set_xticks(x, hist["copies"])
    ax.set_xlabel("Number of identical copies of an answer pattern in the raw data")
    ax.set_ylabel("Answer patterns")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(facecolor=BLUE, label="Observed"),
                       Line2D([], [], marker="D", color=ORANGE, linestyle="", markersize=7, label="Expected if rows were copied at random")],
              frameon=False, loc="upper right", labelcolor=INK_2)
    _title(fig, "Duplicate rows look like random resampling", "369 distinct answer patterns appear 1 to 12 times each (1,492 rows)", y=1.03)
    return _save(fig, path)


# ODDEA
_APP_NAMES = {"youtube": "YouTube", "tiktok": "TikTok", "linkedin": "LinkedIn", "whatsapp": "WhatsApp",
              "wechat": "WeChat", "qq": "QQ", "x": "X", "imo": "imo", "xiaohongshu": "Xiaohongshu"}
_TIME_NAMES = {"early_morning": "6-9 AM", "late_morning": "9 AM-12 PM", "early_afternoon": "12-3 PM",
               "late_afternoon": "3-6 PM", "evening": "5-9 PM", "late_night": "9 PM-12 AM", "after_midnight": "12-6 AM"}


def pretty_feature(name: str) -> str:
    kind, _, rest = name.partition("_")
    if kind == "app":
        return _APP_NAMES.get(rest, rest.title())
    if kind == "time":
        return f"Active {_TIME_NAMES.get(rest, rest)}"
    return f"{rest.title()} (device)"


def oddea_gpa_by_group(table: pd.DataFrame, path: Path) -> Path:
    panels = [("daily_usage_time", list(enc.USAGE), "Daily time on social media"),
              ("origin", ["Myanmar", "Other countries"], "Home country"),
              ("late_night_use", ["Uses 9 PM - 12 AM", "Does not"], "Late-night use (9 PM - 12 AM)")]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.4), sharex=True,
                             gridspec_kw={"height_ratios": [4, 2, 2], "hspace": 0.5})
    for ax, (grouping, order, title) in zip(axes, panels):
        sub = table[table["grouping"] == grouping]
        wide = sub.pivot(index="group", columns="gpa_band", values="pct_of_group").loc[order, GPA_LEVELS]
        sizes = sub.drop_duplicates("group").set_index("group").loc[order, "group_size"]
        _stack(ax, wide.to_numpy(), RAMP3, list(order), [f"n={int(s)}" for s in sizes], min_label=5)
        ax.set_title(title, loc="left", fontsize=9, color=INK_2, pad=4)
    fig.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE, label=n) for c, n in zip(RAMP3, GPA_LEVELS)],
               ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.925), fontsize=8.5,
               labelcolor=INK_2, handlelength=1.2, columnspacing=1.4)
    fig.subplots_adjust(top=0.84, left=0.2)
    _title(fig, "GPA band by usage time, origin and late-night use", "% of students in each group; the three panels use the same 158 students", y=0.995)
    return _save(fig, path)


def oddea_feature_effects(binary: pd.DataFrame, path: Path) -> Path:
    sub = binary.sort_values("diff_pp", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    y = np.arange(len(sub))
    for yi, r in sub.iterrows():
        sig = r["q"] < 0.05
        color = BLUE if sig else GREY
        ax.plot([r["diff_ci_lo_pp"], r["diff_ci_hi_pp"]], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(r["diff_pp"], yi, "o", color=color, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.4)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(y, [f"{pretty_feature(f)}  (n={n})" for f, n in zip(sub["feature"], sub["n_users"])], fontsize=8.5)
    ax.set_xlabel("Difference in % of students with GPA above 3.50: users minus non-users (percentage points; line = 95% CI)")
    _hgrid(ax)
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, linewidth=2, label="significant after FDR correction (q < 0.05)"),
                       Line2D([], [], marker="o", color=GREY, linewidth=2, label="not significant after correction")],
              frameon=False, loc="upper left", labelcolor=INK_2)
    _title(fig, "Which habits go with a GPA above 3.50?", "30 apps, times of day and devices tested; n = number of students who use / are active", y=0.995)
    fig.subplots_adjust(top=0.92, left=0.26)
    return _save(fig, path)


def oddea_odds_ratios(table: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.4))
    t = table.iloc[::-1].reset_index(drop=True)
    for yi, r in t.iterrows():
        ax.plot([r["ci_lo"], r["ci_hi"]], [yi, yi], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(r["odds_ratio"], yi, "o", color=BLUE, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.4)
        ax.text(1.02, yi, f"{r['odds_ratio']:.2f}  [{r['ci_lo']:.2f}-{r['ci_hi']:.2f}]", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.5, color=INK)
    ax.axvline(1, color=AXIS, linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.4, 9)
    ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.set_yticks(range(len(t)), t["unit"])
    ax.set_xlabel("Odds ratio for GPA above 3.50 (log scale; 1 = no effect; line = 95% bootstrap CI)")
    _hgrid(ax)
    _title(fig, "Late-night use and origin both stand out; usage time does not", "Logistic regression, all four factors together (158 students)", y=1.06)
    return _save(fig, path)
