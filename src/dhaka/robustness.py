"""Dhaka: how much can the main findings be trusted with 369 students?

Part 1: split-half replication - 500 random splits of the students into two halves; in each half the
        same correlations are computed. A finding "replicates" when both halves give p<0.05 with the same sign.
Part 2: bootstrap stability - which habit is most strongly related to academic impact in each of 1000
        bootstrap samples (is the top-3 list stable?).
Part 3: power - the smallest correlation this sample could reliably detect (80% power, 5% level), for the
        whole sample and for the subgroup sizes used elsewhere.
Part 4: platform - how big could the effect of the most-used platform be? Epsilon-squared (share of rank
        variance) with a bootstrap upper bound, next to the same number for daily hours and the habit index.

Run with:  python -m src.dhaka.robustness
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.dhaka.data import HABITS, label, load_frame, partial_spearman, save_figure, save_table, section
from src.plots import AXIS, GREY, GRID, INK_2, ORANGE, RAMP3, SURFACE, _title

N_SPLITS = 500
N_BOOT = 1000
FINDINGS = {
    "Habit index vs academic impact": lambda d: _sp(d.DistractionIndex, d.AcademicImpact),
    "Daily hours vs academic impact": lambda d: _sp(d.SocialMediaHours, d.AcademicImpact),
    "Hours vs academic impact, habit index fixed": lambda d: _partial(d, "SocialMediaHours", "AcademicImpact", ["DistractionIndex"]),
    "Gender (female) vs academic impact": lambda d: _sp(d.is_female, d.AcademicImpact),
    "Age group vs academic impact": lambda d: _sp(d.AgeGroup, d.AcademicImpact),
}  # fmt: skip


def _sp(x, y) -> tuple[float, float]:
    r = stats.spearmanr(x, y)
    return float(r[0]), float(r[1])


def _partial(d: pd.DataFrame, x: str, y: str, controls: list[str]) -> tuple[float, float]:
    """Partial Spearman with a t-test p-value (n - 2 - number of controls degrees of freedom)."""
    r = partial_spearman(d[x], d[y], d[controls])
    df = len(d) - 2 - len(controls)
    t = r * np.sqrt(df / max(1e-12, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), df))


def split_half(df: pd.DataFrame, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    records = []
    for s in range(N_SPLITS):
        order = rng.permutation(len(df))
        halves = (df.iloc[order[: len(df) // 2]], df.iloc[order[len(df) // 2 :]])
        for name, fn in FINDINGS.items():
            (r1, p1), (r2, p2) = fn(halves[0]), fn(halves[1])
            records.append({"split": s, "finding": name, "rho_a": r1, "rho_b": r2, "replicated": bool(p1 < 0.05 and p2 < 0.05 and np.sign(r1) == np.sign(r2)),
                            "same_sign": bool(np.sign(r1) == np.sign(r2))})  # fmt: skip
    raw = pd.DataFrame(records)
    rows = []
    for name in FINDINGS:
        g = raw[raw.finding == name]
        rho = pd.concat([g.rho_a, g.rho_b])
        rows.append({"finding": name, "full_sample_rho": FINDINGS[name](df)[0], "half_rho_median": rho.median(), "half_rho_p2_5": rho.quantile(0.025), "half_rho_p97_5": rho.quantile(0.975),
                     "pct_splits_replicated": 100 * g.replicated.mean(), "pct_splits_same_sign": 100 * g.same_sign.mean()})  # fmt: skip
    return pd.DataFrame(rows), raw


def bootstrap_top_habits(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = df.AcademicImpact.to_numpy()
    x = df[HABITS].to_numpy()
    top1 = np.zeros(len(HABITS))
    top3 = np.zeros(len(HABITS))
    for _ in range(N_BOOT):
        i = rng.integers(0, len(df), len(df))
        yr = stats.rankdata(y[i])
        rho = np.array([np.corrcoef(stats.rankdata(x[i, j]), yr)[0, 1] for j in range(len(HABITS))])
        order = np.argsort(-rho)
        top1[order[0]] += 1
        top3[order[:3]] += 1
    out = pd.DataFrame({"habit": HABITS, "label": [label(h) for h in HABITS], "pct_first": 100 * top1 / N_BOOT, "pct_top3": 100 * top3 / N_BOOT})
    return out.sort_values("pct_top3", ascending=False, ignore_index=True)


def min_detectable_rho(n: int, n_controls: int = 0, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest correlation detected with the given power (Fisher z approximation)."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(np.tanh(z / np.sqrt(n - 3 - n_controls)))


def power_table(df: pd.DataFrame) -> pd.DataFrame:
    sizes = {"All students": len(df), "Female": int((df.Gender == "Female").sum()), "Male": int((df.Gender == "Male").sum()),
             "Age 18-24": int((df.AgeGroup == 1).sum()), "Age 25-34": int((df.AgeGroup == 2).sum()), "Below 18": int((df.AgeGroup == 0).sum())}  # fmt: skip
    rows = [{"group": g, "n": n, "min_detectable_rho": min_detectable_rho(n), "min_detectable_rho_3_controls": min_detectable_rho(n, 3)} for g, n in sizes.items()]
    return pd.DataFrame(rows)


def _epsilon_sq(values: np.ndarray, groups: np.ndarray) -> float:
    h = stats.kruskal(*[values[groups == g] for g in np.unique(groups)])[0]
    return float(h * (len(values) + 1) / (len(values) ** 2 - 1))  # = H / (n - 1) approx.


def platform_bound(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    plat = df.MostUsedPlatform.to_numpy()
    rows = []
    for outcome in ("AcademicImpact", "ProductivityImpact"):
        y = df[outcome].to_numpy()
        obs = _epsilon_sq(y, plat)
        null = np.array([_epsilon_sq(y, rng.permutation(plat)) for _ in range(500)])
        boot = []
        for _ in range(500):
            i = rng.integers(0, len(df), len(df))
            boot.append(_epsilon_sq(y[i], plat[i]))
        rows.append({"outcome": outcome, "predictor": "Most used platform (8 groups)", "effect_size": obs, "null_95th_pct": np.percentile(null, 95), "boot_upper_95": np.percentile(boot, 95),
                     "kruskal_p": stats.kruskal(*[y[plat == g] for g in np.unique(plat)])[1]})  # fmt: skip
        for col, name in [("SocialMediaHours", "Daily hours (spearman rho squared)"), ("DistractionIndex", "Habit index (spearman rho squared)")]:
            rows.append({"outcome": outcome, "predictor": name, "effect_size": stats.spearmanr(df[col], y)[0] ** 2, "null_95th_pct": np.nan, "boot_upper_95": np.nan, "kruskal_p": np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame, raw: pd.DataFrame, top: pd.DataFrame, power: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1.1, 1, 0.9], "wspace": 0.95})
    ax = axes[0]
    y = np.arange(len(summary))[::-1]
    ax.axvline(0, color=AXIS, linewidth=1)
    for yi, r in zip(y, summary.itertuples()):
        ax.hlines(yi, r.half_rho_p2_5, r.half_rho_p97_5, color=RAMP3[1] if r.pct_splits_replicated > 80 else GREY, linewidth=2.4)
        ax.scatter([r.full_sample_rho], [yi], s=46, color=RAMP3[2] if r.pct_splits_replicated > 80 else "#888888", edgecolor=SURFACE, zorder=3)
    ax.set_yticks(y, [f"{textwrap(r.finding)}\nreplicated in {r.pct_splits_replicated:.0f}% of splits" for r in summary.itertuples()], fontsize=8.4)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Spearman rho in a random half (95% of halves); dot = full sample")
    ax.set_title("Split-half replication (500 splits)", loc="left", fontsize=10.5, color=INK_2, pad=12)

    ax = axes[1]
    t = top.head(6).iloc[::-1]
    yy = np.arange(len(t))
    ax.barh(yy, t.pct_top3, color=RAMP3[0], height=0.62, label="In top 3")
    ax.barh(yy, t.pct_first, color=RAMP3[2], height=0.62, label="Strongest")
    ax.set_yticks(yy, t.label, fontsize=8.6)
    ax.set_xlim(0, 100)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("% of 1000 bootstrap samples")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("Which habit is strongest for academic impact?", loc="left", fontsize=10.5, color=INK_2, pad=12)

    ax = axes[2]
    n = np.arange(40, 420)
    ax.plot(n, [min_detectable_rho(k) for k in n], color=RAMP3[1], linewidth=2)
    for r in power.itertuples():
        ax.scatter([r.n], [r.min_detectable_rho], s=34, color=ORANGE if r.group == "All students" else RAMP3[2], edgecolor=SURFACE, zorder=3)
        ax.annotate(r.group, (r.n, r.min_detectable_rho), textcoords="offset points", xytext=(5, 5) if r.group != "Male" else (-6, 7), ha="left" if r.group != "Male" else "right", fontsize=8, color=INK_2)
    ax.set_xlabel("Number of students")
    ax.set_ylabel("Smallest detectable |rho| (80% power)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("What the sample can detect", loc="left", fontsize=10.5, color=INK_2, pad=12)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    _title(fig, "Habit and hours findings replicate in random halves; hours beyond habits, gender and age do not show up",
           "Weak or absent effects below about |rho| 0.15 cannot be ruled out with 369 students")  # fmt: skip
    fig.subplots_adjust(top=0.78, left=0.16, right=0.98, bottom=0.14)
    return fig


def textwrap(s: str, width: int = 28) -> str:
    import textwrap as tw

    return "\n".join(tw.wrap(s, width))


def main() -> None:
    df = load_frame()
    summary, raw = split_half(df)
    top = bootstrap_top_habits(df)
    power = power_table(df)
    plat = platform_bound(df)

    section("Dhaka - robustness")
    print("Split-half replication")
    print(summary.round(2).to_string(index=False))
    section("Bootstrap: which habit is strongest for academic impact")
    print(top.round(1).to_string(index=False))
    section("Smallest detectable correlation (80% power, alpha 0.05)")
    print(power.round(3).to_string(index=False))
    section("Platform effect size vs hours and habit index")
    print(plat.round(3).to_string(index=False))

    section("Summary")
    for r in summary.itertuples():
        print(f"{r.finding}: rho {r.full_sample_rho:+.2f}; replicated in {r.pct_splits_replicated:.0f}% of splits (same sign {r.pct_splits_same_sign:.0f}%)")
    print(f"Whole sample can detect |rho| >= {power.iloc[0].min_detectable_rho:.2f}; subgroups of ~57 students only >= {min_detectable_rho(57):.2f}")
    a = plat[(plat.outcome == "AcademicImpact") & plat.predictor.str.startswith("Most used")].iloc[0]
    print(f"Platform on academic impact: epsilon^2 {a.effect_size:.3f} (null 95th pct {a.null_95th_pct:.3f}, bootstrap upper {a.boot_upper_95:.3f}) vs hours rho^2 "
          f"{stats.spearmanr(df.SocialMediaHours, df.AcademicImpact)[0] ** 2:.3f}")  # fmt: skip

    save_table(summary, "robustness_split_half")
    save_table(top, "robustness_top_habits")
    save_table(power, "robustness_power")
    save_table(plat, "robustness_platform_bound")
    save_figure(plot(summary, raw, top, power), "robustness")


if __name__ == "__main__":
    main()