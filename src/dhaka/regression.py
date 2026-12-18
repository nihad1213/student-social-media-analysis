"""Dhaka: every habit judged while the others are held fixed.

Outcome 1: odds of a high reported impact (Often/Always for academic, Moderately/Significantly for
           productivity) - penalised logistic regression (alpha = 1).
Outcome 2: the 0-3 impact score - ordinary linear regression.
Predictors: the 11 study habits, daily hours and age group (each per one standard deviation) and
female (yes vs no). Confidence intervals come from 2000 bootstrap resamples.

The 11 habits are strongly correlated (alpha = 0.94), so single habits get wide intervals even
though the group as a whole matters, and a coefficient can even change sign when its neighbours
are in the model. The variance inflation factors (VIF) show how much each interval is stretched. A cross-validated comparison of nested models shows what each group of
predictors adds (log-loss and AUC; repeated 5-fold, 20 repeats).

Run with:  python -m src.dhaka.regression
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src.dhaka.data import HABITS, label, load_frame, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK, INK_2, SURFACE, _title

OUTCOMES = {"high_academic": "Academic impact (Often/Always)", "high_productivity": "Productivity impact (Moderately/Significantly)"}
SCORES = {"high_academic": "AcademicImpact", "high_productivity": "ProductivityImpact"}
BACKGROUND = ["SocialMediaHours", "AgeGroup", "is_female"]
FEATURES = HABITS + BACKGROUND
N_BOOT = 2000
NAMES = {"is_female": "Female", "SocialMediaHours": "Daily hours on social media", "AgeGroup": "Age group (older = higher)"}


def name(col: str) -> str:
    return NAMES.get(col) or label(col)


def design(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = df[cols].astype(float).copy()
    for c in cols:
        if c != "is_female":
            x[c] = (x[c] - x[c].mean()) / x[c].std()
    return x.to_numpy()


def fit_logit(x, y):
    return LogisticRegression(alpha=1.0, max_iter=3000).fit(x, y)


def bootstrap(df: pd.DataFrame, target: str, kind: str) -> pd.DataFrame:
    x, y = design(df, FEATURES), df[target].to_numpy()
    fit = (lambda a, b: fit_logit(a, b).coef_[0]) if kind == "logit" else (lambda a, b: LinearRegression().fit(a, b).coef_)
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
    out = pd.DataFrame({"feature": FEATURES, "label": [name(c) for c in FEATURES], "coef": point, "ci_lo": lo, "ci_hi": hi})
    out["p"] = np.minimum(1.0, 2 * np.minimum((boots <= 0).mean(axis=0), (boots >= 0).mean(axis=0)))
    if kind == "logit":
        out["odds_ratio"], out["or_lo"], out["or_hi"] = np.exp(out.coef), np.exp(out.ci_lo), np.exp(out.ci_hi)
    return out.assign(target=target, scaling=["yes vs no" if c == "is_female" else "per 1 SD" for c in FEATURES])


def vif(df: pd.DataFrame) -> pd.DataFrame:
    x = design(df, FEATURES)
    rows = []
    for j, c in enumerate(FEATURES):
        rest = np.delete(x, j, axis=1)
        pred = LinearRegression().fit(rest, x[:, j]).predict(rest)
        r2 = 1 - ((x[:, j] - pred) ** 2).sum() / ((x[:, j] - x[:, j].mean()) ** 2).sum()
        rows.append({"feature": c, "label": name(c), "vif": 1 / (1 - r2)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False, ignore_index=True)


def cv_compare(df: pd.DataFrame, target: str) -> pd.DataFrame:
    y = df[target].to_numpy()
    index = df[["DistractionIndex"]].assign(DistractionIndex=lambda d: d.DistractionIndex)
    work = df.assign(index_only=index.DistractionIndex)
    sets = {
        "Nothing (base rate)": [],
        "Hours": ["SocialMediaHours"],
        "Hours, age, gender": BACKGROUND,
        "Habit index (one number)": ["index_only"],
        "Habit index + hours, age, gender": ["index_only"] + BACKGROUND,
        "All 11 habits": HABITS,
        "All 11 habits + hours, age, gender": FEATURES,
    }
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0).split(work, y))
    rows = []
    for nm, cols in sets.items():
        ll, auc = [], []
        x = design(work, cols) if cols else None
        for train, test in splits:
            p = np.full(len(test), y[train].mean()) if x is None else fit_logit(x[train], y[train]).predict_proba(x[test])[:, 1]
            ll.append(log_loss(y[test], p, labels=[0, 1]))
            auc.append(0.5 if x is None else roc_auc_score(y[test], p))
        rows.append({"target": target, "predictors": nm, "cv_log_loss": np.mean(ll), "log_loss_sd": np.std(ll), "cv_auc": np.mean(auc), "auc_sd": np.std(auc)})
    out = pd.DataFrame(rows)
    out["improvement_vs_base"] = out.cv_log_loss.iloc[0] - out.cv_log_loss
    return out


def plot(high: pd.DataFrame, cv: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.9), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.8})
    ax = axes[0]
    t = high.sort_values("odds_ratio").reset_index(drop=True)
    y = np.arange(len(t))
    colors = np.where((t.or_lo > 1) | (t.or_hi < 1), BLUE, GREY)
    ax.axvline(1, color=AXIS, linewidth=1)
    ax.hlines(y, t.or_lo, t.or_hi, color=colors, linewidth=2.2)
    ax.scatter(t.odds_ratio, y, s=44, color=colors, edgecolor=SURFACE, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_yticks(y, [f"{a} ({b})" for a, b in zip(t.label, t.scaling)], fontsize=8.4)
    ax.set_xlabel("Odds ratio of reporting Often/Always (log scale; line = 95% bootstrap CI)")
    ax.set_title("Each factor with all others held fixed", loc="left", fontsize=10.5, color=INK_2, pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    c = cv.iloc[1:].reset_index(drop=True)
    y = np.arange(len(c))[::-1]
    ax.barh(y, c.improvement_vs_base, color=[BLUE if "habit" in p.lower() else GREY for p in c.predictors], height=0.55)
    for yi, v, a in zip(y, c.improvement_vs_base, c.cv_auc):
        ax.text(v + 0.006, yi, f"AUC {a:.2f}", va="center", fontsize=8.3, color=INK_2)
    ax.set_yticks(y, c.predictors, fontsize=8.4)
    ax.set_xlim(0, c.improvement_vs_base.max() * 1.3)
    ax.set_xlabel("Gain in cross-validated log-loss over the base rate (higher = better)")
    ax.set_title("What each group of predictors adds", loc="left", fontsize=10.5, color=INK_2, pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    _title(fig, "The habits matter as a group; hours, age and gender add nothing to them", "Odds of reporting a high academic impact (Often/Always), 369 students; blue = interval excludes 1, so only two single habits stand out")
    fig.subplots_adjust(top=0.82, left=0.24, right=0.97, bottom=0.12)
    return fig


def main() -> None:
    df = load_frame()
    logit = {t: bootstrap(df, t, "logit") for t in OUTCOMES}
    linear = {t: bootstrap(df, SCORES[t], "linear") for t in OUTCOMES}
    v = vif(df)
    cv = pd.concat([cv_compare(df, t) for t in OUTCOMES], ignore_index=True)

    for t, title in OUTCOMES.items():
        section(f"Odds of a high reported impact: {title}")
        print(logit[t][["label", "scaling", "odds_ratio", "or_lo", "or_hi", "p"]].round(3).to_string(index=False))
    section("Academic impact score (0-3): linear regression")
    print(linear["high_academic"][["label", "coef", "ci_lo", "ci_hi", "p"]].round(3).to_string(index=False))
    section("Variance inflation factors (above 5 means the interval is stretched by correlation with other predictors)")
    print(v.round(2).drop(columns="feature").to_string(index=False))
    section("Cross-validated comparison of nested models")
    print(cv.round(4).to_string(index=False))

    section("Summary")
    for t, title in OUTCOMES.items():
        d = logit[t]
        sig = d[(d.or_lo > 1) | (d.or_hi < 1)]
        print(f"{title}: factors whose interval excludes 1: " + (", ".join(f"{a} (OR {b:.2f})" for a, b in zip(sig.label, sig.odds_ratio)) or "none"))
    a = cv[cv.target == "high_academic"].set_index("predictors")
    print("Academic impact, cross-validated AUC: hours {:.2f}; hours+age+gender {:.2f}; habit index {:.2f}; all 11 habits {:.2f}; everything {:.2f}".format(
        a.at["Hours", "cv_auc"], a.at["Hours, age, gender", "cv_auc"], a.at["Habit index (one number)", "cv_auc"],
        a.at["All 11 habits", "cv_auc"], a.at["All 11 habits + hours, age, gender", "cv_auc"]))  # fmt: skip
    print(f"VIF: {int((v.vif > 5).sum())} of {len(v)} predictors above 5 (largest {v.vif.max():.1f}, {v.label.iloc[0]})")

    save_table(pd.concat(logit.values(), ignore_index=True), "regression_odds_ratios")
    save_table(pd.concat(linear.values(), ignore_index=True), "regression_linear")
    save_table(v, "regression_vif")
    save_table(cv, "regression_cv")
    save_figure(plot(logit["high_academic"], cv[cv.target == "high_academic"].reset_index(drop=True)), "regression")


if __name__ == "__main__":
    main()
