"""ODDEA: how well can GPA be predicted from social media habits and background?

Targets: GPA above 3.50 (84 students) and GPA below 3.00 (24 students).
Models: logistic regression and random forest, scored by ROC AUC in repeated stratified 5-fold
cross-validation (0.5 = coin flip). With only 158 students the scores are noisy, so every score comes
with its spread and a label-shuffling test shows what "no signal" looks like.

Feature sets go from "usage time only" to "everything", with and without home country, to show
what adds information.

Run with:  python -m src.oddea.models      (takes about 4 minutes)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.oddea.data import app_name, load_oddea, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK_2, ORANGE, SURFACE, _title

N_REPEATS = 6
N_SHUFFLES = 100


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    dummies = [c for c in df.columns if c.startswith(("app_", "time_", "device_")) and df[c].sum() >= 10]
    habits = ["usage", "n_apps", "n_time_slots", "time_late_night", "device_tablet", "device_laptop"]
    demo = ["age", "family", "year", "is_female"]
    return {
        "Daily usage time only": ["usage"],
        "Usage + number of apps, slots, devices": ["usage", "n_apps", "n_time_slots", "n_devices"],
        "Habits (+ late-night, tablet, laptop)": habits,
        "Background (age, year, family, gender)": demo,
        "Home country (Myanmar or not) only": ["is_myanmar"],
        "Habits + background": habits + demo,
        "Habits + background + country": habits + demo + ["is_myanmar"],
        "All apps, time slots, devices": dummies,
        "All apps, time slots, devices + country": dummies + ["is_myanmar"],
    }


def make_models() -> dict:
    return {
        "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
        "Random forest": lambda: RandomForestClassifier(200, min_samples_leaf=3, random_state=0, n_jobs=-1),
    }


def cv_auc(factory, x: np.ndarray, y: np.ndarray, splits) -> np.ndarray:
    scores = []
    for train, test in splits:
        model = factory().fit(x[train], y[train])
        scores.append(roc_auc_score(y[test], model.predict_proba(x[test])[:, 1]))
    return np.array(scores)


def score_table(df: pd.DataFrame) -> pd.DataFrame:
    sets, models = feature_sets(df), make_models()
    rows = []
    for target in ("high_gpa", "low_gpa"):
        y = df[target].to_numpy()
        splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=0).split(df, y))
        for set_name, cols in sets.items():
            x = df[cols].to_numpy().astype(float)
            for model_name, factory in models.items():
                s = cv_auc(factory, x, y, splits)
                rows.append({"target": target, "features": set_name, "n_features": len(cols), "model": model_name,
                             "auc": s.mean(), "auc_sd": s.std(), "auc_ci_lo": np.percentile(s, 2.5), "auc_ci_hi": np.percentile(s, 97.5)})  # fmt: skip
    return pd.DataFrame(rows)


def shuffle_null(df: pd.DataFrame, cols: list[str], target: str = "high_gpa") -> np.ndarray:
    """Mean CV AUC of logistic regression when the target is randomly shuffled (what 'no signal' scores)."""
    x = df[cols].to_numpy().astype(float)
    y = df[target].to_numpy()
    rng = np.random.default_rng(0)
    factory = make_models()["Logistic regression"]
    out = []
    for _ in range(N_SHUFFLES):
        ys = rng.permutation(y)
        out.append(cv_auc(factory, x, ys, list(StratifiedKFold(5, shuffle=True, random_state=0).split(x, ys))).mean())
    return np.array(out)


def importances(df: pd.DataFrame) -> pd.DataFrame:
    sets = feature_sets(df)
    cols = sets["Habits + background + country"]
    x, y = df[cols].to_numpy().astype(float), df.high_gpa.to_numpy()
    names = {c: (app_name(c) if c.startswith("app_") else c) for c in cols}
    nice = {"usage": "Daily usage time", "n_apps": "Number of apps", "n_time_slots": "Number of time slots",
            "time_late_night": "Active 9 PM - 12 AM", "device_tablet": "Uses a tablet", "device_laptop": "Uses a laptop",
            "age": "Age", "family": "Family status", "year": "Year of study", "is_female": "Female",
            "is_myanmar": "Home country: Myanmar"}  # fmt: skip
    drops = {c: [] for c in cols}
    for train, test in RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=1).split(x, y):
        model = RandomForestClassifier(200, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(x[train], y[train])
        imp = permutation_importance(model, x[test], y[test], scoring="roc_auc", n_repeats=5, random_state=0)
        for c, v in zip(cols, imp.importances_mean):
            drops[c].append(v)
    out = pd.DataFrame([{"feature": nice.get(c, names[c]), "importance_auc_drop": np.mean(v), "sd": np.std(v)} for c, v in drops.items()])
    return out.sort_values("importance_auc_drop", ascending=False).reset_index(drop=True)


def plot(scores: pd.DataFrame, null: np.ndarray, imp: pd.DataFrame):
    hi = scores[scores.target == "high_gpa"]
    order = list(dict.fromkeys(hi.features))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.8), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.95})
    _title(fig, "Predicting a GPA above 3.50 is hard: every feature set stays close to chance",
           "Cross-validated AUC (0.5 = coin flip); grey band = 95% range of shuffled-label scores. Right: what the random forest relies on.")  # fmt: skip
    y = np.arange(len(order))
    lo, hi_null = np.percentile(null, [2.5, 97.5])
    a1.axvspan(lo, hi_null, color=GRID, zorder=0)
    a1.axvline(0.5, color=AXIS, linewidth=1)
    for model, color, off in (("Logistic regression", BLUE, -0.14), ("Random forest", ORANGE, 0.14)):
        sub = hi[hi.model == model].set_index("features").loc[order]
        a1.errorbar(sub.auc, y + off, xerr=sub.auc_sd, fmt="o", color=color, ecolor=color, elinewidth=1.4, markersize=6,
                    markeredgecolor=SURFACE, label=model, zorder=3)  # fmt: skip
    a1.set_yticks(y, order)
    a1.set_xlabel("ROC AUC (dot = mean, line = ±1 SD across folds)")
    a1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, labelcolor=INK_2, fontsize=8.5)
    top = imp.head(8).iloc[::-1].reset_index(drop=True)
    a2.barh(np.arange(len(top)), top.importance_auc_drop, xerr=top.sd, color=BLUE, height=0.62,
            error_kw={"ecolor": GREY, "elinewidth": 1.2, "capsize": 2})  # fmt: skip
    a2.set_yticks(np.arange(len(top)), top.feature)
    a2.axvline(0, color=AXIS, linewidth=1)
    a2.set_xlabel("Drop in AUC when the feature is shuffled")
    for ax in (a1, a2):
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(top=1 - 1.0 / fig.get_figheight(), left=0.27, right=0.97)
    return fig


def main() -> None:
    df = load_oddea()
    sets = feature_sets(df)
    scores = score_table(df)
    null_all = shuffle_null(df, sets["Habits + background + country"])
    imp = importances(df)

    section("ODDEA - predicting GPA")
    print(f"n={len(df)}; above 3.50: {int(df.high_gpa.sum())}; below 3.00: {int(df.low_gpa.sum())}")
    for target, label in (("high_gpa", "GPA above 3.50"), ("low_gpa", "GPA below 3.00")):
        print(f"\n{label}")
        sub = scores[scores.target == target].pivot(index="features", columns="model", values="auc").loc[list(sets)]
        print(sub.round(3).to_string())

    lo, hi = np.percentile(null_all, [2.5, 97.5])
    best = scores[(scores.target == "high_gpa") & (scores.features == "Habits + background + country")]
    print(f"\nShuffled-label AUC (no signal): mean {null_all.mean():.3f}, 95% range {lo:.3f}-{hi:.3f}")
    for _, r in best.iterrows():
        p = (1 + (null_all >= r.auc).sum()) / (1 + len(null_all)) if r.model == "Logistic regression" else float("nan")
        print(f"{r.model}: AUC {r.auc:.3f}" + (f"; label-shuffling p={p:.3f}" if p == p else ""))

    section("What the random forest relies on (habits + background + country)")
    print(imp.round(3).to_string(index=False))

    section("Summary")
    usage = scores[(scores.target == "high_gpa") & (scores.features == "Daily usage time only")].auc.max()
    country = scores[(scores.target == "high_gpa") & (scores.features == "Home country (Myanmar or not) only")].auc.max()
    allf = scores[(scores.target == "high_gpa") & (scores.features == "Habits + background + country")].auc.max()
    print(f"Best AUC from usage time only {usage:.2f}; from home country only {country:.2f}; from habits + background + country {allf:.2f}")

    save_table(scores, "model_scores")
    save_table(imp, "model_importance")
    save_table(pd.DataFrame({"shuffled_auc": null_all}), "model_shuffle_null")
    save_figure(plot(scores, null_all, imp), "models")


if __name__ == "__main__":
    main()
