"""ODDEA: do the associations with GPA look the same inside Myanmar (124) and outside it (34)?

Myanmar students have much higher GPA and use different apps, so a pooled association can be produced
by the country difference alone (Simpson's paradox). Here every variable is correlated with the GPA
band separately in each group. The two correlations are compared with a bootstrap CI for their
difference, and we check how many variables keep the same sign in both groups.

The "others" group is small (34), so its estimates are wide; read it as a consistency check, not
as a finding on its own.

Run with:  python -m src.oddea.origin_split
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.oddea.data import binary_feature_columns, feature_label, load_oddea, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, ORANGE, SURFACE, _title
from src.stats_utils import fdr

ORDINAL = ["usage", "n_apps", "n_time_slots", "age", "year", "family", "is_female"]
MIN_PER_CELL = 5  # a yes/no variable needs at least this many yes and no in both groups
N_BOOT = 1000


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(stats.spearmanr(x, y)[0])


def eligible(df: pd.DataFrame, col: str) -> bool:
    if col in ORDINAL:
        return True
    for _, sub in df.groupby("is_myanmar"):
        k = int(sub[col].sum())
        if k < MIN_PER_CELL or len(sub) - k < MIN_PER_CELL:
            return False
    return True


def split_table(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    cols = [c for c in ORDINAL + binary_feature_columns(df, 10) if eligible(df, c)]
    groups = {1: df[df.is_myanmar == 1], 0: df[df.is_myanmar == 0]}
    rows = []
    for col in cols:
        r = {"feature": col, "label": feature_label(col)}
        boots = {}
        for g, sub in groups.items():
            x, y = sub[col].to_numpy(), sub.gpa.to_numpy()
            name = "myanmar" if g else "others"
            r[f"rho_{name}"] = _rho(x, y)
            r[f"p_{name}"] = stats.spearmanr(x, y)[1]
            idx = rng.integers(0, len(sub), (N_BOOT, len(sub)))
            boots[name] = np.array([_rho(x[i], y[i]) for i in idx])
            r[f"ci_lo_{name}"], r[f"ci_hi_{name}"] = np.nanpercentile(boots[name], [2.5, 97.5])
        diff = boots["myanmar"] - boots["others"]
        r["difference"] = r["rho_myanmar"] - r["rho_others"]
        r["diff_ci_lo"], r["diff_ci_hi"] = np.nanpercentile(diff, [2.5, 97.5])
        r["diff_p"] = float(min(1.0, 2 * min(np.nanmean(diff <= 0), np.nanmean(diff >= 0))))
        r["pooled_rho"] = _rho(df[col].to_numpy(), df.gpa.to_numpy())
        rows.append(r)
    out = pd.DataFrame(rows)
    out["same_sign"] = np.sign(out.rho_myanmar) == np.sign(out.rho_others)
    out["diff_q"] = fdr(out.diff_p)
    return out.sort_values("rho_myanmar", ascending=False).reset_index(drop=True)


def plot(t: pd.DataFrame):
    t = t.reindex(t.rho_myanmar.abs().sort_values(ascending=False).index).head(20).sort_values("rho_myanmar").reset_index(drop=True)
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(9.5, 0.4 * len(t) + 2.3))
    ax.axvline(0, color=AXIS, linewidth=1)
    for name, color, off, label in (("myanmar", BLUE, -0.14, "Myanmar students (n=124)"), ("others", ORANGE, 0.14, "Other students (n=34)")):
        ax.hlines(y + off, t[f"ci_lo_{name}"], t[f"ci_hi_{name}"], color=color, linewidth=1.6, alpha=0.9)
        ax.scatter(t[f"rho_{name}"], y + off, s=36, color=color, edgecolor=SURFACE, zorder=3, label=label)
    ax.set_yticks(y, t.label)
    ax.set_xlabel("Spearman correlation with GPA band inside the group (line = 95% bootstrap CI)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK_2, fontsize=8.5)
    _title(fig, "Same variables, separate groups", "The 20 variables with the strongest correlation inside Myanmar; the small 'others' group has wide intervals")
    fig.subplots_adjust(top=1 - 1.1 / fig.get_figheight(), left=0.27)
    return fig


def main() -> None:
    df = load_oddea()
    t = split_table(df)

    section("ODDEA - Myanmar vs other students")
    print(f"{len(t)} variables with enough students in every cell")
    cols = ["label", "pooled_rho", "rho_myanmar", "rho_others", "difference", "diff_p", "diff_q"]
    print(t[cols].round(3).to_string(index=False))

    section("Consistency checks")
    print(f"Same sign in both groups: {int(t.same_sign.sum())} of {len(t)} variables")
    rho, p = stats.spearmanr(t.rho_myanmar, t.rho_others)
    print(f"Correlation between the two groups' effect sizes across variables: rho={rho:.2f}, p={p:.3f}")
    strong_pooled = t.pooled_rho.abs() >= 0.1
    opposite = ((np.sign(t.rho_myanmar) != np.sign(t.pooled_rho)) & (t.rho_myanmar.abs() >= 0.1)) | (
        (np.sign(t.rho_others) != np.sign(t.pooled_rho)) & (t.rho_others.abs() >= 0.1)
    )
    flips = t[strong_pooled & opposite]
    print("Variables with a pooled correlation of at least 0.1 whose sign is reversed (at least 0.1) in one group "
          "(possible Simpson's paradox):", ", ".join(flips.label) or "none")  # fmt: skip
    sig = t[t.diff_q < 0.05]
    print("Variables whose effect differs between the groups after FDR:", ", ".join(sig.label) or "none")
    strong = t[(t.p_myanmar < 0.05)]
    print("Significant inside Myanmar (uncorrected):", ", ".join(f"{a} ({b:+.2f})" for a, b in zip(strong.label, strong.rho_myanmar)) or "none")
    strong = t[(t.p_others < 0.05)]
    print("Significant inside the others (uncorrected):", ", ".join(f"{a} ({b:+.2f})" for a, b in zip(strong.label, strong.rho_others)) or "none")

    save_table(t, "origin_split")
    save_figure(plot(t), "origin_split")


if __name__ == "__main__":
    main()
