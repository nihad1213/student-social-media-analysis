"""Dhaka: how well can the reported impact be predicted, and with which kind of model?

Outcomes: reported academic impact and productivity impact, each as "high" (Often/Always, or
Moderately/Significantly) versus "low". All 369 unique students are used (no duplicate rows, so
no leakage); everything is cross-validated (5-fold, 5 repeats) and the folds are the same for
every model.

Part 1: three kinds of model (logistic regression, random forest, gradient boosting) on three sets
        of predictors (hours only, the habit index, all 11 habits + hours + age + gender).
Part 2: a label-shuffle check - AUC when the answers are randomly reassigned (should be 0.5).
Part 3: learning curve - does more data help? (logistic regression, 20% to 100% of the training folds)
Part 4: calibration - when the model says 70%, is it right 70% of the time? (out-of-fold predictions)
Part 5: does a model built for academic impact also predict productivity impact?

The habits and the outcome come from the same person in one questionnaire, so high scores say
that the answers are consistent with each other, not that a real grade can be predicted.

Run with:  python -m src.dhaka.models
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dhaka.data import HABITS, load_frame, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, ORANGE, SURFACE, _title

TARGETS = {"high_academic": "Academic impact", "high_productivity": "Productivity impact"}
BACKGROUND = ["SocialMediaHours", "AgeGroup", "is_female"]
FEATURE_SETS = {
    "Hours only": ["SocialMediaHours"],
    "Habit index": ["DistractionIndex"],
    "All 11 habits + hours, age, gender": HABITS + BACKGROUND,
}
MODELS = {
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=3000)),
    "Random forest": lambda: RandomForestClassifier(300, min_samples_leaf=3, random_state=0, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, random_state=0),
}
N_REPEATS = 5


def make_splits(y: np.ndarray, n_repeats: int = N_REPEATS, seed: int = 0):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=seed).split(np.zeros(len(y)), y))


def cv_run(factory, x: np.ndarray, y: np.ndarray, splits, train_fraction: float = 1.0, seed: int = 0):
    """(per-fold AUC, log-loss, Brier, out-of-fold probabilities averaged over repeats)."""
    rng = np.random.default_rng(seed)
    auc, ll, br = [], [], []
    oof = np.zeros(len(y))
    counts = np.zeros(len(y))
    for train, test in splits:
        if train_fraction < 1:
            train = rng.choice(train, int(len(train) * train_fraction), replace=False)
            if len(np.unique(y[train])) < 2:
                continue
        p = factory().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
        auc.append(roc_auc_score(y[test], p))
        ll.append(log_loss(y[test], p, labels=[0, 1]))
        br.append(brier_score_loss(y[test], p))
        oof[test] += p
        counts[test] += 1
    return np.array(auc), np.array(ll), np.array(br), oof / np.maximum(counts, 1)


def compare(df: pd.DataFrame, target: str) -> pd.DataFrame:
    y = df[target].to_numpy()
    splits = make_splits(y)
    rows = []
    base = [log_loss(y[t], np.full(len(t), y[tr].mean())) for tr, t in splits]
    rows.append({"target": target, "features": "-", "model": "Always predict the base rate", "auc": 0.5, "auc_sd": 0.0, "log_loss": np.mean(base), "brier": np.nan})
    for fs, cols in FEATURE_SETS.items():
        x = df[cols].to_numpy(float)
        for mname, factory in MODELS.items():
            auc, ll, br, _ = cv_run(factory, x, y, splits)
            rows.append({"target": target, "features": fs, "model": mname, "auc": auc.mean(), "auc_sd": auc.std(), "log_loss": ll.mean(), "brier": br.mean()})
    return pd.DataFrame(rows)


def shuffle_check(df: pd.DataFrame, target: str, n_shuffle: int = 100, seed: int = 0) -> dict:
    y = df[target].to_numpy()
    x = df[FEATURE_SETS["All 11 habits + hours, age, gender"]].to_numpy(float)
    splits = make_splits(y, n_repeats=1)
    real = np.mean(cv_run(MODELS["Logistic regression"], x, y, splits)[0])
    rng = np.random.default_rng(seed)
    null = [np.mean(cv_run(MODELS["Logistic regression"], x, rng.permutation(y), splits)[0]) for _ in range(n_shuffle)]
    return {"target": target, "real_auc": real, "shuffled_mean": np.mean(null), "shuffled_p95": np.percentile(null, 95), "p": (1 + sum(v >= real for v in null)) / (n_shuffle + 1)}


def learning_curve(df: pd.DataFrame, target: str = "high_academic") -> pd.DataFrame:
    y = df[target].to_numpy()
    splits = make_splits(y)
    rows = []
    for name, cols in (("Hours only", FEATURE_SETS["Hours only"]), ("All 11 habits + hours, age, gender", FEATURE_SETS["All 11 habits + hours, age, gender"])):
        x = df[cols].to_numpy(float)
        for frac in (0.2, 0.35, 0.5, 0.75, 1.0):
            auc = cv_run(MODELS["Logistic regression"], x, y, splits, train_fraction=frac)[0]
            rows.append({"features": name, "train_fraction": frac, "n_train": int(frac * 0.8 * len(y)), "auc": auc.mean(), "auc_sd": auc.std()})
    return pd.DataFrame(rows)


def calibration(df: pd.DataFrame, target: str = "high_academic", bins: int = 8) -> pd.DataFrame:
    y = df[target].to_numpy()
    x = df[FEATURE_SETS["All 11 habits + hours, age, gender"]].to_numpy(float)
    oof = cv_run(MODELS["Logistic regression"], x, y, make_splits(y))[3]
    bin_id = pd.qcut(pd.Series(oof).rank(method="first"), bins, labels=False)
    return pd.DataFrame({"p": oof, "y": y, "bin": bin_id}).groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index()


def cross_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold probabilities for academic impact, scored against both outcomes."""
    cols = FEATURE_SETS["All 11 habits + hours, age, gender"]
    x = df[cols].to_numpy(float)
    ya, yp = df.high_academic.to_numpy(), df.high_productivity.to_numpy()
    oof = cv_run(MODELS["Logistic regression"], x, ya, make_splits(ya))[3]
    return pd.DataFrame([
        {"trained_for": "Academic impact", "scored_on": "Academic impact", "auc": roc_auc_score(ya, oof)},
        {"trained_for": "Academic impact", "scored_on": "Productivity impact", "auc": roc_auc_score(yp, oof)},
    ])  # fmt: skip


def plot(res: pd.DataFrame, curve: pd.DataFrame, cal: pd.DataFrame, shuffle: dict):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.3), gridspec_kw={"width_ratios": [1.3, 1, 1], "wspace": 0.5})
    ax = axes[0]
    r = res[(res.target == "high_academic") & (res.features != "-")]
    order = ["Hours only", "Habit index", "All 11 habits + hours, age, gender"]
    markers = {"Logistic regression": "o", "Random forest": "s", "Gradient boosting": "^"}
    for i, fs in enumerate(order):
        d = r[r.features == fs]
        for j, (_, row) in enumerate(d.iterrows()):
            ax.errorbar(row.auc, i + (j - 1) * 0.18, xerr=row.auc_sd, color=BLUE if fs != "Hours only" else GREY, marker=markers[row.model],
                        markersize=7, markeredgecolor=SURFACE, linewidth=1.6, capsize=0)  # fmt: skip
    ax.axvline(0.5, color=AXIS, linewidth=1)
    ax.axvspan(shuffle["shuffled_mean"] - (shuffle["shuffled_p95"] - shuffle["shuffled_mean"]), shuffle["shuffled_p95"], color=GRID, zorder=0)
    ax.set_yticks(range(3), ["Hours only", "Habit index\n(one number)", "All 11 habits +\nhours, age, gender"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("Cross-validated AUC (whisker = SD over folds)")
    ax.set_title("Which model matters little, the predictors a lot", loc="left", fontsize=10.5, color=INK_2, pad=26)
    h = [plt.Line2D([], [], marker=m, ls="", color=INK_2, markersize=6.5, label=n) for n, m in markers.items()]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.2, labelcolor=INK_2, handletextpad=0.2, columnspacing=0.9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    ax = axes[1]
    for fs, color in (("Hours only", GREY), ("All 11 habits + hours, age, gender", BLUE)):
        d = curve[curve.features == fs]
        ax.plot(d.n_train, d.auc, color=color, linewidth=2.2, marker="o", markersize=6, markeredgecolor=SURFACE)
        ax.fill_between(d.n_train, d.auc - d.auc_sd, d.auc + d.auc_sd, color=color, alpha=0.15, linewidth=0)
    ax.text(curve.n_train.max(), curve[curve.features == "Hours only"].auc.iloc[-1] - 0.045, "Hours only", ha="right", fontsize=8.6, color=INK_2)
    ax.text(curve.n_train.max(), curve[curve.features != "Hours only"].auc.iloc[-1] + 0.03, "All predictors", ha="right", fontsize=8.6, color=INK_2)
    ax.set_xlabel("Students used for training")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("More data helps only a little", loc="left", fontsize=10.5, color=INK_2, pad=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ax = axes[2]
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.2)
    ax.plot(cal.predicted, cal.observed, color=BLUE, linewidth=2.2, marker="o", markersize=7, markeredgecolor=SURFACE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted chance of a high impact")
    ax.set_ylabel("Share who actually report one")
    ax.set_title("Calibration: lowest group under-predicted", loc="left", fontsize=10.5, color=INK_2, pad=8)
    ax.text(0.97, 0.05, "diagonal = perfect", ha="right", fontsize=8.3, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _title(fig, "The reported academic impact is predictable from the habits, not from the hours", "Cross-validated on 369 unique students (shaded band = range of AUC from randomly shuffled answers)")
    fig.subplots_adjust(top=0.78, left=0.14, right=0.985, bottom=0.14)
    return fig


def main() -> None:
    df = load_frame()
    res = pd.concat([compare(df, t) for t in TARGETS], ignore_index=True)
    shuf = pd.DataFrame([shuffle_check(df, t) for t in TARGETS])
    curve = learning_curve(df)
    cal = calibration(df)
    cross = cross_outcome(df)

    for t, title in TARGETS.items():
        section(f"{title}: cross-validated performance")
        print(res[res.target == t].drop(columns="target").round(3).to_string(index=False))
    section("Label-shuffle check (logistic regression, all predictors)")
    print(shuf.round(3).to_string(index=False))
    section("Learning curve (logistic regression, academic impact)")
    print(curve.round(3).to_string(index=False))
    section("Calibration of the logistic regression (out-of-fold, academic impact)")
    print(cal.round(3).to_string(index=False))
    section("Does a model built for academic impact predict productivity impact?")
    print(cross.round(3).to_string(index=False))

    section("Summary")
    a = res[(res.target == "high_academic") & (res.features != "-")]
    best = a.loc[a.auc.idxmax()]
    spread = a[a.features == "All 11 habits + hours, age, gender"].auc
    print(f"Academic impact: hours only AUC {a[a.features == 'Hours only'].auc.max():.2f}; habit index {a[a.features == 'Habit index'].auc.max():.2f}; "
          f"all predictors {spread.min():.2f}-{spread.max():.2f} across the three model types; best {best.model} on {best.features} ({best.auc:.2f})")  # fmt: skip
    print(f"Shuffled answers give AUC {shuf.shuffled_mean.iloc[0]:.2f} (95th percentile {shuf.shuffled_p95.iloc[0]:.2f}); real {shuf.real_auc.iloc[0]:.2f}")
    print(f"Learning curve: AUC {curve[curve.features != 'Hours only'].auc.iloc[0]:.2f} with {curve.n_train.min()} students, {curve[curve.features != 'Hours only'].auc.iloc[-1]:.2f} with {curve.n_train.max()}")
    print(f"The academic model scores AUC {cross.auc.iloc[1]:.2f} on productivity impact (vs {cross.auc.iloc[0]:.2f} on its own target)")

    save_table(res, "model_comparison")
    save_table(shuf, "model_shuffle_check")
    save_table(curve, "model_learning_curve")
    save_table(cal, "model_calibration")
    save_table(cross, "model_cross_outcome")
    save_figure(plot(res, curve, cal, shuf.iloc[0].to_dict()), "models")


if __name__ == "__main__":
    main()
