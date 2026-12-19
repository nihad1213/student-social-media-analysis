"""Dhaka: what the 1123 duplicate rows are, and what they do to the results.

The cleaned Dhaka file has 1492 rows but only 369 different answer patterns; some patterns appear
12 times. This script looks at how the copies are distributed and ordered:

Part 1: how many rows share each pattern, compared with what random resampling would give. If the
        1492 rows were drawn with replacement from N original students, the number of copies of
        each student follows a Poisson distribution with mean 1492 / N. N is estimated from the
        zero-truncated Poisson fit (patterns that were never drawn cannot be seen).
Part 2: where the copies sit in the file (adjacent rows? far apart?) compared with random order.
Part 3: do patterns that repeat more often belong to different kinds of students?
Part 4: do the main correlations change between the 1492 rows and the 369 unique patterns, and how
        much too narrow would the confidence intervals be if the copies were treated as new students?

This cannot prove how the file was made; it only shows whether the copies behave like random
resampling of one set of about 375 respondents.

Run with:  python -m src.dhaka.duplicates
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.dhaka.data import HABITS, label, load_all_rows, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, ORANGE, SURFACE, _title
from src.stats_utils import spearman_bootstrap_ci

N_SIM = 2000
TOP = 9  # copy counts of TOP or more are shown together


def fit_truncated_poisson(copies: np.ndarray) -> tuple[float, float]:
    """(lambda, estimated number of original students) from copy counts of the observed patterns."""
    mean = copies.mean()
    lam = optimize.brentq(lambda l: l / (1 - np.exp(-l)) - mean, 1e-6, 50)
    return float(lam), float(len(copies) / (1 - np.exp(-lam)))


def copies_table(copies: np.ndarray, lam: float, n_hat: float) -> pd.DataFrame:
    rows = []
    for k in range(1, TOP + 1):
        obs = int((copies >= k).sum()) if k == TOP else int((copies == k).sum())
        exp = n_hat * (stats.poisson.sf(TOP - 1, lam) if k == TOP else stats.poisson.pmf(k, lam))
        rows.append({"copies": f"{TOP}+" if k == TOP else str(k), "k": k, "observed_patterns": obs, "expected_patterns": exp})
    return pd.DataFrame(rows)


def copies_gof(copies: np.ndarray, lam: float, n_hat: float, n_rows: int, seed: int = 0) -> dict:
    """Parametric bootstrap: draw n_rows rows from round(n_hat) equally likely students and compare."""
    rng = np.random.default_rng(seed)
    n_students = int(round(n_hat))

    def stat(c: np.ndarray) -> float:
        t = copies_table(c, lam, n_hat)
        return float((((t.observed_patterns - t.expected_patterns) ** 2) / t.expected_patterns).sum())

    observed = stat(copies)
    sims = []
    for _ in range(N_SIM):
        draw = np.bincount(rng.integers(0, n_students, n_rows), minlength=n_students)
        sims.append(stat(draw[draw > 0]))
    return {"chi2": observed, "p": (1 + sum(s >= observed for s in sims)) / (N_SIM + 1), "sim_median": float(np.median(sims))}


def order_check(pattern_ids: np.ndarray, seed: int = 0) -> dict:
    """Adjacent copies and median gap between copies, against random reshuffles of the file order."""
    def measure(ids: np.ndarray) -> tuple[int, float]:
        order = np.argsort(ids, kind="stable")
        s_ids, pos = ids[order], order
        same = s_ids[1:] == s_ids[:-1]
        gaps = np.abs(np.diff(pos))[same]
        return int((gaps == 1).sum()), float(np.median(gaps))

    adj, med = measure(pattern_ids)
    rng = np.random.default_rng(seed)
    sims = [measure(rng.permutation(pattern_ids)) for _ in range(500)]
    adj_sims, med_sims = np.array([s[0] for s in sims]), np.array([s[1] for s in sims])
    return {
        "adjacent_copies": adj, "adjacent_random_mean": adj_sims.mean(), "median_gap": med, "median_gap_random_mean": med_sims.mean(),
        "median_gap_random_p05": np.percentile(med_sims, 5), "median_gap_random_p95": np.percentile(med_sims, 95),
    }  # fmt: skip


def trait_table(unique: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["DistractionIndex", "AcademicImpact", "ProductivityImpact", "SocialMediaHours", "AgeGroup"]:
        rho, p = stats.spearmanr(unique[col], unique.copies)
        lo, hi = spearman_bootstrap_ci(unique[col], unique.copies)
        rows.append({"trait": col, "rho_with_copies": rho, "ci_lo": lo, "ci_hi": hi, "p": p})
    return pd.DataFrame(rows)


def sensitivity(all_rows: pd.DataFrame, unique: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in HABITS + ["DistractionIndex", "SocialMediaHours", "AgeGroup"]:
        r_all = stats.spearmanr(all_rows[col], all_rows.AcademicImpact)[0]
        r_uni = stats.spearmanr(unique[col], unique.AcademicImpact)[0]
        rows.append({"item": col, "label": label(col), "rho_all_1492_rows": r_all, "rho_unique_369": r_uni, "difference": r_all - r_uni})
    return pd.DataFrame(rows)


def interval_widths(all_rows: pd.DataFrame, unique: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in (("All 1492 rows (copies treated as students)", all_rows), ("369 unique patterns", unique)):
        lo, hi = spearman_bootstrap_ci(d.DistractionIndex, d.AcademicImpact)
        rows.append({"sample": name, "n": len(d), "rho": stats.spearmanr(d.DistractionIndex, d.AcademicImpact)[0], "ci_lo": lo, "ci_hi": hi, "ci_width": hi - lo})
    return pd.DataFrame(rows)


def top_patterns(unique: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    cols = ["copies", "DistractionIndex", "AcademicImpact", "ProductivityImpact", "SocialMediaHours", "AgeGroup", "Gender", "MostUsedPlatform"]
    return unique.sort_values("copies", ascending=False).head(n)[cols].reset_index(drop=True)


def plot(table: pd.DataFrame, sens: pd.DataFrame, widths: pd.DataFrame, lam: float, n_hat: float):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.3), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})
    ax = axes[0]
    x = np.arange(len(table))
    ax.bar(x, table.observed_patterns, color=BLUE, width=0.62, label="Observed")
    ax.plot(x, table.expected_patterns, color=ORANGE, linewidth=2.2, marker="o", markersize=6, markeredgecolor=SURFACE, label=f"Random resampling of about {n_hat:.0f} students")
    ax.set_xticks(x, table.copies)
    ax.set_xlabel("Rows that share the same answers (copies)")
    ax.set_ylabel("Number of answer patterns")
    ax.set_title("Copies behave like random resampling", loc="left", fontsize=10.5, color=INK_2, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.6, labelcolor=INK_2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ax = axes[1]
    ax.plot([-0.05, 0.8], [-0.05, 0.8], color=AXIS, linewidth=1.2, zorder=0)
    ax.scatter(sens.rho_unique_369, sens.rho_all_1492_rows, s=46, color=BLUE, edgecolor=SURFACE, zorder=3)
    ax.set_xlim(-0.1, 0.8)
    ax.set_ylim(-0.1, 0.8)
    ax.set_xlabel("Correlation with academic impact, 369 unique patterns")
    ax.set_ylabel("Same, all 1492 rows")
    ax.set_title("The correlations do not change", loc="left", fontsize=10.5, color=INK_2, pad=26)
    w = widths.set_index("sample").ci_width
    ax.text(0.0, 1.03, f"But the 95% interval of one correlation is {w.iloc[1] / w.iloc[0]:.1f} times too narrow if copies count as students",
            transform=ax.transAxes, fontsize=7.8, color=INK_2, ha="left", va="bottom")  # fmt: skip
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    _title(fig, "The duplicate rows look like one set of respondents, copied at random", "1492 rows, 369 different answer patterns")
    fig.subplots_adjust(top=0.78, left=0.07, right=0.98, bottom=0.14)
    return fig


def main() -> None:
    all_rows = load_all_rows()
    unique = all_rows.drop_duplicates("pattern_id").reset_index(drop=True)
    copies = unique.copies.to_numpy()
    lam, n_hat = fit_truncated_poisson(copies)
    table = copies_table(copies, lam, n_hat)
    gof = copies_gof(copies, lam, n_hat, len(all_rows))
    order = order_check(all_rows.pattern_id.to_numpy())
    traits = trait_table(unique)
    sens = sensitivity(all_rows, unique)
    widths = interval_widths(all_rows, unique)
    top = top_patterns(unique)

    section("Dhaka - duplicate rows")
    print(f"{len(all_rows)} rows, {len(unique)} different answer patterns; copies per pattern: mean {copies.mean():.2f}, maximum {copies.max()}")
    print(f"Zero-truncated Poisson fit: lambda = {lam:.2f}; estimated original students N = {n_hat:.0f} ({n_hat - len(unique):.0f} never drawn)")
    section("Copies per pattern: observed vs random resampling")
    print(table.drop(columns="k").round(1).to_string(index=False))
    print(f"Goodness of fit: chi-square {gof['chi2']:.1f}, simulated median {gof['sim_median']:.1f}, p = {gof['p']:.3f}")
    section("Where the copies sit in the file")
    print(pd.Series(order).round(1).to_string())
    section("Do patterns with more copies differ? (Spearman with number of copies, unique patterns)")
    print(traits.round(3).to_string(index=False))
    section("Correlation with academic impact: 1492 rows vs 369 unique")
    print(sens.round(3).drop(columns="item").to_string(index=False))
    print(f"Largest difference: {sens.difference.abs().max():.3f}")
    section("Interval width for the habit index vs academic impact")
    print(widths.round(3).to_string(index=False))
    section("Most repeated patterns")
    print(top.round(2).to_string(index=False))

    section("Summary")
    print(f"Copies per pattern fit random resampling of about {n_hat:.0f} students with mean {lam:.1f} copies each (chi-square p = {gof['p']:.2f}).")
    print(f"Order in the file: {order['adjacent_copies']} copies sit in adjacent rows (random order gives about {order['adjacent_random_mean']:.1f}); "
          f"median gap {order['median_gap']:.0f} rows (random {order['median_gap_random_p05']:.0f}-{order['median_gap_random_p95']:.0f})")  # fmt: skip
    print(f"Correlations with and without copies differ by at most {sens.difference.abs().max():.2f}; "
          f"treating copies as students makes the interval {widths.ci_width.iloc[1] / widths.ci_width.iloc[0]:.1f} times too narrow")  # fmt: skip
    print("Patterns with more copies are not different kinds of students: " + ", ".join(f"{a} {b:+.2f}" for a, b in zip(traits.trait, traits.rho_with_copies)))

    save_table(table.drop(columns="k"), "duplicate_copies")
    save_table(pd.Series({**order, **gof, "lambda": lam, "estimated_original_students": n_hat}).rename("value").rename_axis("metric").reset_index(), "duplicate_checks")
    save_table(traits, "duplicate_traits")
    save_table(sens, "duplicate_sensitivity")
    save_table(widths, "duplicate_interval_widths")
    save_table(top, "duplicate_top_patterns")
    save_figure(plot(table, sens, widths, lam, n_hat), "duplicates")


if __name__ == "__main__":
    main()
