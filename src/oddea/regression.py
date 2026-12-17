"""ODDEA: multivariable models, so that each factor is judged while the others are held fixed.

Three models with bootstrap confidence intervals (2000 resamples):
  1. Odds of a GPA above 3.50   (penalised logistic regression, 10 predictors)
  2. Odds of a GPA below 3.00   (only 24 such students, so only 4 predictors)
  3. GPA band as a number 0-2   (linear regression, same predictors as model 1)

Yes/no predictors give the effect of "yes"; the counts and ordinal scales (usage, apps, age, year,
family) are scaled so the effect is per one standard deviation. A light L2 penalty (C=1) keeps the
estimates stable with 158 students; this shrinks effects slightly towards zero.

Finally, a cross-validated log-loss comparison shows whether habits add anything beyond home country.

Run with:  python -m src.oddea.regression
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold

from src.oddea.data import feature_label, load_oddea, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, SURFACE, _title

SCALED = ["usage", "n_apps", "age", "year", "family"]
FULL = ["is_myanmar", "usage", "n_apps", "time_late_night", "age", "year", "family", "is_female", "device_tablet", "device_laptop"]
SMALL = ["is_myanmar", "n_apps", "time_late_night", "age"]
N_BOOT = 2000


def design(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = df[cols].astype(float).copy()
    for c in SCALED:
        if c in x:
            x[c] = (x[c] - x[c].mean()) / x[c].std()
    return x.to_numpy()


def fit_logistic(x, y):
    return LogisticRegression(C=1.0, max_iter=2000).fit(x, y)


def bootstrap(df: pd.DataFrame, cols: list[str], target: str, kind: str) -> pd.DataFrame:
    x, y = design(df, cols), df[target].to_numpy()
    fit = (lambda a, b: fit_logistic(a, b).coef_[0]) if kind == "logit" else (lambda a, b: LinearRegression().fit(a, b).coef_)
    point = fit(x, y)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if kind == "logit" and len(np.unique(y[i])) < 2:
            continue
        boots.append(fit(x[i], y[i]))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    p = np.minimum(1.0, 2 * np.minimum((boots <= 0).mean(axis=0), (boots >= 0).mean(axis=0)))
    out = pd.DataFrame({"feature": cols, "label": [feature_label(c) for c in cols], "coef": point, "ci_lo": lo, "ci_hi": hi, "p": p})
    if kind == "logit":
        for c in ("coef", "ci_lo", "ci_hi"):
            out["odds_ratio" if c == "coef" else f"or_{c[3:]}"] = np.exp(out[c])
    out["target"], out["scaling"] = target, ["per 1 SD" if c in SCALED else "yes vs no" for c in cols]
    return out


def mcfadden(df: pd.DataFrame, cols: list[str], target: str) -> float:
    x, y = design(df, cols), df[target].to_numpy()
    p = fit_logistic(x, y).predict_proba(x)[:, 1]
    null = np.full(len(y), y.mean())
    return float(1 - log_loss(y, p) / log_loss(y, null))


def cv_logloss(df: pd.DataFrame, target: str) -> pd.DataFrame:
    y = df[target].to_numpy()
    sets = {
        "Nothing (base rate)": [],
        "Home country only": ["is_myanmar"],
        "Habits only (usage, apps, late night)": ["usage", "n_apps", "time_late_night"],
        "Home country + habits": ["is_myanmar", "usage", "n_apps", "time_late_night"],
        "All 10 predictors": FULL,
    }
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0).split(df, y))
    rows = []
    for name, cols in sets.items():
        losses = []
        for train, test in splits:
            if cols:
                x = design(df, cols)
                p = fit_logistic(x[train], y[train]).predict_proba(x[test])[:, 1]
            else:
                p = np.full(len(test), y[train].mean())
            losses.append(log_loss(y[test], p, labels=[0, 1]))
        rows.append({"target": target, "predictors": name, "cv_log_loss": np.mean(losses), "sd": np.std(losses)})
    out = pd.DataFrame(rows)
    out["improvement_vs_base"] = out.cv_log_loss.iloc[0] - out.cv_log_loss
    return out


def plot(high: pd.DataFrame, low: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.85})
    for ax, t, title in ((axes[0], high, "GPA above 3.50 (84 students)"), (axes[1], low, "GPA below 3.00 (24 students)")):
        t = t.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(t))
        colors = np.where((t.or_lo > 1) | (t.or_hi < 1), BLUE, GREY)
        ax.axvline(1, color=AXIS, linewidth=1)
        ax.hlines(y, t.or_lo, t.or_hi, color=colors, linewidth=2.2)
        ax.scatter(t.odds_ratio, y, s=44, color=colors, edgecolor=SURFACE, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 10])
        ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "10"])
        ax.minorticks_off()
        ax.set_yticks(y, [f"{l} ({s})" for l, s in zip(t.label, t.scaling)], fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10, color=INK_2)
        ax.set_xlabel("Odds ratio (log scale; line = 95% bootstrap CI)")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    _title(fig, "Each factor with the others held fixed", "Blue = interval excludes 1 (no effect). Odds ratio above 1 = higher odds of the outcome.")
    fig.subplots_adjust(top=1 - 1.3 / fig.get_figheight(), left=0.27, right=0.97)
    return fig


def main() -> None:
    df = load_oddea()
    high = bootstrap(df, FULL, "high_gpa", "logit")
    low = bootstrap(df, SMALL, "low_gpa", "logit")
    lin = bootstrap(df, FULL, "gpa", "linear")
    fit = pd.DataFrame(
        [{"model": "above 3.50", "mcfadden_r2": mcfadden(df, FULL, "high_gpa")},
         {"model": "below 3.00", "mcfadden_r2": mcfadden(df, SMALL, "low_gpa")}]
    )  # fmt: skip
    ll = pd.concat([cv_logloss(df, "high_gpa"), cv_logloss(df, "low_gpa")], ignore_index=True)

    section("Model 1: odds of GPA above 3.50")
    print(high[["label", "scaling", "odds_ratio", "or_lo", "or_hi", "p"]].round(3).to_string(index=False))
    section("Model 2: odds of GPA below 3.00 (4 predictors)")
    print(low[["label", "scaling", "odds_ratio", "or_lo", "or_hi", "p"]].round(3).to_string(index=False))
    section("Model 3: GPA band (0-2), linear")
    print(lin[["label", "scaling", "coef", "ci_lo", "ci_hi", "p"]].round(3).to_string(index=False))
    section("In-sample fit (McFadden pseudo R-squared)")
    print(fit.round(3).to_string(index=False))
    section("Cross-validated log-loss (lower is better; 'improvement' > 0 beats the base rate)")
    print(ll.round(4).to_string(index=False))

    section("Summary")
    for name, t in (("above 3.50", high), ("below 3.00", low)):
        sig = t[(t.or_lo > 1) | (t.or_hi < 1)]
        print(f"Odds of GPA {name}, predictors whose interval excludes 1: " + (", ".join(f"{a} (OR {b:.2f})" for a, b in zip(sig.label, sig.odds_ratio)) or "none"))
    sig = lin[(lin.ci_lo > 0) | (lin.ci_hi < 0)]
    print("GPA band, predictors whose interval excludes 0: " + (", ".join(f"{a} ({b:+.2f})" for a, b in zip(sig.label, sig.coef)) or "none"))
    h = ll[ll.target == "high_gpa"].set_index("predictors")
    print(f"Cross-validated log-loss for GPA above 3.50: base {h.loc['Nothing (base rate)', 'cv_log_loss']:.3f}, "
          f"country only {h.loc['Home country only', 'cv_log_loss']:.3f}, country + habits {h.loc['Home country + habits', 'cv_log_loss']:.3f}")  # fmt: skip

    save_table(pd.concat([high, low], ignore_index=True), "regression_odds_ratios")
    save_table(lin, "regression_linear")
    save_table(ll, "regression_cv_logloss")
    save_figure(plot(high, low), "regression")


if __name__ == "__main__":
    main()
