"""ODDEA: do two habits or traits work together on GPA?

Seven yes/no traits (heavy use, many apps, late-night use, Myanmar, older, female, later year) are
combined in all 21 pairs. For each pair a linear model  GPA band ~ A + B + A x B  is fitted and the
interaction coefficient (does the effect of A change when B is present?) gets a bootstrap CI and
p-value, corrected for 21 tests. The cell averages of the strongest pair are shown as well.

With 158 students these tests have little power, so only large interactions can show up.

Run with:  python -m src.oddea.interactions
"""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.oddea.data import load_oddea, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, ORANGE, SURFACE, _title
from src.stats_utils import fdr

N_BOOT = 2000


def traits(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Heavy use (5+ hours a day)": (df.usage >= 2).astype(int),
            "Many apps (above median)": (df.n_apps > df.n_apps.median()).astype(int),
            "Active 9 PM-12 AM": df.time_late_night,
            "Myanmar": df.is_myanmar,
            "Aged 21 or older": (df.age >= 1).astype(int),
            "Female": df.is_female,
            "Year 3 or later": (df.year >= 3).astype(int),
        }
    )


def _fit(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones_like(a), a, b, a * b]).astype(float)
    return np.linalg.lstsq(design, y, rcond=None)[0]


def interaction_table(t: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = len(y)
    idx = rng.integers(0, n, (N_BOOT, n))
    rows = []
    for a_name, b_name in combinations(t.columns, 2):
        a, b = t[a_name].to_numpy(), t[b_name].to_numpy()
        coef = _fit(a, b, y)
        boots = np.array([_fit(a[i], b[i], y[i]) for i in idx])
        inter = boots[:, 3]
        cells = {(i, j): int(((a == i) & (b == j)).sum()) for i in (0, 1) for j in (0, 1)}
        rows.append(
            {
                "trait_a": a_name, "trait_b": b_name, "smallest_cell": min(cells.values()),
                "effect_a_without_b": coef[1], "effect_a_with_b": coef[1] + coef[3], "interaction": coef[3],
                "ci_lo": np.percentile(inter, 2.5), "ci_hi": np.percentile(inter, 97.5),
                "p": float(min(1.0, 2 * min(np.mean(inter <= 0), np.mean(inter >= 0)))),
            }
        )  # fmt: skip
    out = pd.DataFrame(rows)
    out["q"] = fdr(out.p)
    return out.sort_values("p").reset_index(drop=True)


def cell_table(t: pd.DataFrame, df: pd.DataFrame, a_name: str, b_name: str) -> pd.DataFrame:
    rows = []
    for i in (0, 1):
        for j in (0, 1):
            m = (t[a_name] == i) & (t[b_name] == j)
            rows.append({"a": a_name, "a_value": i, "b": b_name, "b_value": j, "n": int(m.sum()),
                         "mean_gpa_band": df.gpa[m].mean(), "pct_above_350": 100 * df.high_gpa[m].mean(),
                         "pct_below_300": 100 * df.low_gpa[m].mean()})  # fmt: skip
    return pd.DataFrame(rows)


def plot(res: pd.DataFrame, cells: pd.DataFrame):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 7.2), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.72})
    r = res.reindex(res.interaction.abs().sort_values().index).reset_index(drop=True)
    y = np.arange(len(r))
    colors = np.where((r.ci_lo > 0) | (r.ci_hi < 0), BLUE, GREY)
    a1.axvline(0, color=AXIS, linewidth=1)
    a1.hlines(y, r.ci_lo, r.ci_hi, color=colors, linewidth=2.0)
    a1.scatter(r.interaction, y, s=40, color=colors, edgecolor=SURFACE, zorder=3)
    a1.set_yticks(y, [f"{a}  x  {b}" for a, b in zip(r.trait_a, r.trait_b)], fontsize=8)
    a1.set_xlabel("Interaction coefficient on the GPA band (0-2) (line = 95% bootstrap CI;\nblue = CI excludes 0, before correcting for 21 tests)")  # fmt: skip
    a1.xaxis.grid(True, color=GRID, linewidth=0.8)
    a1.set_axisbelow(True)
    a1.tick_params(axis="y", length=0)

    a_name, b_name = cells.a.iloc[0], cells.b.iloc[0]
    x = np.arange(2)
    for j, (color, off) in enumerate(((GREY, -0.12), (ORANGE, 0.12))):
        sub = cells[cells.b_value == j]
        a2.plot(x + off, sub.mean_gpa_band, "o-", color=color, markersize=7, markeredgecolor=SURFACE, linewidth=1.8,
                label=f"{b_name}: {'yes' if j else 'no'}")  # fmt: skip
        for xi, v, k in zip(x + off, sub.mean_gpa_band, sub.n):
            a2.annotate(f"n={k}", (xi, v), textcoords="offset points", xytext=(0, 10 if j else -16), ha="center", fontsize=8, color=INK_2)
    a2.set_xticks(x, ["no", "yes"])
    a2.set_xlabel(a_name)
    a2.set_ylabel("Average GPA band (0-2)")
    a2.yaxis.grid(True, color=GRID, linewidth=0.8)
    a2.set_axisbelow(True)
    a2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), labelcolor=INK_2, fontsize=8.5)
    _title(fig, "Pairs of traits: does one change the effect of the other?", "Left: all 21 interactions. Right: the pair with the smallest p-value")
    fig.subplots_adjust(top=1 - 1.0 / fig.get_figheight(), left=0.3, right=0.97)
    return fig


def main() -> None:
    df = load_oddea()
    t = traits(df)
    res = interaction_table(t, df.gpa.to_numpy())
    top = res.iloc[0]
    cells = cell_table(t, df, top.trait_a, top.trait_b)

    section("ODDEA - interactions between traits")
    print("Trait prevalence:", ", ".join(f"{c} {100 * t[c].mean():.0f}%" for c in t.columns))
    print(res.round(3).to_string(index=False))

    section("Strongest pair")
    print(cells.round(2).to_string(index=False))

    section("Summary")
    sig = res[res.q < 0.05]
    print("Interactions significant after FDR (21 tests):", ", ".join(f"{a} x {b}" for a, b in zip(sig.trait_a, sig.trait_b)) or "none")
    raw = res[res.p < 0.05]
    print(f"Interactions with an uncorrected p below 0.05: {len(raw)} of {len(res)} (about 1 is expected by chance)")

    save_table(res, "interactions")
    save_table(cells, "interactions_top_pair_cells")
    save_figure(plot(res, cells), "interactions")


if __name__ == "__main__":
    main()
