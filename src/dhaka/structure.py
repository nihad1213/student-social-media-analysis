"""Dhaka: are the 11 study habits one scale, one spectrum, or separate groups of students?

Part 1: reliability - Cronbach's alpha, item-rest correlations, alpha if an item is dropped.
Part 2: dimensions - PCA of the 11 habits, compared with PCA of the same data with every column
        shuffled on its own (parallel analysis, 95th percentile). Components above that line are real.
Part 3: groups - k-means for k = 2..6. Silhouette is compared with artificial students who form a
        single smooth spectrum: same answer shares per question and same correlations between
        questions, but no groups (a Gaussian copula). A split of a smooth spectrum already gives a
        silhouette of about 0.3-0.4, so only a clear excess over that means real groups.
        Stability is the agreement (adjusted Rand index) of clusterings fitted on bootstrap samples.
Part 4: straight-lining - students who give the same answer to all 11 habits, and whether the
        main correlations survive without them.

Run with:  python -m src.dhaka.structure
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.dhaka.data import HABITS, label, load_frame, save_figure, save_table, section
from src.plots import AXIS, BLUE, GREY, GRID, INK, INK_2, ORANGE, RAMP4, SURFACE, _title
from src.stats_utils import cronbach_alpha

N_PARALLEL = 500
N_NULL = 100
N_BOOT = 100


def standardise(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / x.std(axis=0)


def eigenvalues(x: np.ndarray) -> np.ndarray:
    return np.sort(np.linalg.eigvalsh(np.corrcoef(x, rowvar=False)))[::-1]


def parallel_analysis(x: np.ndarray, n_rep: int = N_PARALLEL, seed: int = 0) -> np.ndarray:
    """95th percentile of eigenvalues when every column is shuffled independently."""
    rng = np.random.default_rng(seed)
    eig = np.array([eigenvalues(np.column_stack([rng.permutation(c) for c in x.T])) for _ in range(n_rep)])
    return np.percentile(eig, 95, axis=0)


def reliability(items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in items.columns:
        rest = items.drop(columns=col)
        rows.append(
            {
                "item": col, "label": label(col), "item_rest_rho": stats.spearmanr(items[col], rest.sum(axis=1))[0],
                "alpha_if_dropped": cronbach_alpha(rest),
            }
        )  # fmt: skip
    return pd.DataFrame(rows).sort_values("item_rest_rho", ascending=False, ignore_index=True)


def single_spectrum(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Artificial students without groups: same answer shares and correlations as `z`, Gaussian core."""
    draw = rng.multivariate_normal(np.zeros(z.shape[1]), np.corrcoef(z, rowvar=False), size=len(z))
    out = np.empty_like(z)
    for j in range(z.shape[1]):
        out[np.argsort(draw[:, j], kind="stable"), j] = np.sort(z[:, j])
    return out


def cluster_scan(z: np.ndarray, ks=range(2, 7), seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    nulls = [single_spectrum(z, rng) for _ in range(N_NULL)]
    rows = []
    for k in ks:
        km = KMeans(k, n_init=20, random_state=seed).fit(z)
        sil = silhouette_score(z, km.labels_)
        null = [silhouette_score(n, KMeans(k, n_init=5, random_state=seed).fit_predict(n)) for n in nulls]
        aris = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(z), len(z))
            boot = KMeans(k, n_init=5, random_state=seed).fit(z[i])
            aris.append(adjusted_rand_score(km.labels_, boot.predict(z)))
        rows.append(
            {
                "k": k, "silhouette": sil, "null_silhouette_mean": np.mean(null), "null_silhouette_p95": np.percentile(null, 95),
                "p_vs_smooth_spectrum": (1 + sum(v >= sil for v in null)) / (len(null) + 1),
                "stability_ari": np.mean(aris), "smallest_cluster": int(np.bincount(km.labels_).min()),
            }
        )
    return pd.DataFrame(rows)


def two_group_profile(df: pd.DataFrame, z: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """Who is in the lower-habit and the higher-habit group of the k=2 clustering."""
    labels = KMeans(2, n_init=20, random_state=seed).fit_predict(z)
    labels = np.where(labels == labels[np.argmax(df.DistractionIndex.to_numpy())], 1, 0)
    rows = []
    for g, name in ((0, "Lower-habit group"), (1, "Higher-habit group")):
        d = df[labels == g]
        rows.append(
            {
                "group": name, "n": len(d), "mean_distraction_index": d.DistractionIndex.mean(), "mean_academic_impact": d.AcademicImpact.mean(),
                "pct_often_always_academic": 100 * d.high_academic.mean(), "pct_over_3_hours": 100 * d.heavy.mean(),
                "mean_age_group": d.AgeGroup.mean(), "pct_female": 100 * d.is_female.mean(),
            }
        )
    return pd.DataFrame(rows)


def straight_liners(df: pd.DataFrame) -> pd.DataFrame:
    same = df[HABITS].nunique(axis=1) == 1
    rows = []
    for name, d in (("All students", df), ("Without straight-liners", df[~same])):
        rho_i = stats.spearmanr(d.DistractionIndex, d.AcademicImpact)[0]
        rho_h = stats.spearmanr(d.SocialMediaHours, d.AcademicImpact)[0]
        rows.append({"group": name, "n": len(d), "rho_index_vs_academic": rho_i, "rho_hours_vs_academic": rho_h, "alpha_habits": cronbach_alpha(d[HABITS])})
    return pd.DataFrame(rows).assign(n_straight_liners=int(same.sum()))


def plot(eig, par, loadings, pcs, impact, scan):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), gridspec_kw={"hspace": 0.5, "wspace": 0.85})
    k = np.arange(1, len(eig) + 1)

    ax = axes[0, 0]
    ax.plot(k, eig, color=BLUE, linewidth=2.2, marker="o", markersize=6, markeredgecolor=SURFACE, label="Observed")
    ax.plot(k, par, color=GREY, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, label="Shuffled data (95th percentile)")
    ax.set_xticks(k)
    ax.set_xlabel("Component")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("One component stands out", loc="left", fontsize=10.5, color=INK_2, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK_2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ax = axes[0, 1]
    order = loadings.sort_values().index
    ax.barh(range(len(order)), loadings[order], color=BLUE, height=0.62)
    ax.set_yticks(range(len(order)), [label(c) for c in order], fontsize=8.3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Loading on component 1")
    ax.set_title(f"Every habit loads on it ({100 * eig[0] / eig.sum():.0f}% of variance)", loc="left", fontsize=10.5, color=INK_2, pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)

    ax = axes[1, 0]
    ax.plot(scan.k, scan.silhouette, color=BLUE, linewidth=2.2, marker="o", markersize=6, markeredgecolor=SURFACE, label="Observed")
    ax.plot(scan.k, scan.null_silhouette_p95, color=GREY, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, label="One smooth spectrum (95th percentile)")
    ax.set_xticks(scan.k)
    ax.set_xlabel("Number of groups (k)")
    ax.set_ylabel("Silhouette")
    ax.set_title("Only k = 2 and 3 beat a smooth spectrum", loc="left", fontsize=10.5, color=INK_2, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8.5, labelcolor=INK_2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    ax = axes[1, 1]
    rng = np.random.default_rng(1)
    jitter = rng.normal(0, 0.05, (len(pcs), 2))
    for level, color in zip(range(4), RAMP4):
        m = impact == level
        ax.scatter(pcs[m, 0] + jitter[m, 0], pcs[m, 1] + jitter[m, 1], s=16, color=color, edgecolor=SURFACE, linewidth=0.5, alpha=0.95,
                   label=["Rarely", "Sometimes", "Often", "Always"][level])  # fmt: skip
    ax.set_xlabel("Component 1 (overall habit level)")
    ax.set_ylabel("Component 2")
    ax.set_title("Reported academic impact along the spectrum", loc="left", fontsize=10.5, color=INK_2, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False, fontsize=8.5, labelcolor=INK_2, handletextpad=0.2, columnspacing=1.0)
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=0)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=0)

    for a in axes.ravel():
        a.spines["left"].set_visible(a is not axes[0, 1])
    _title(fig, "The 11 habits form one scale, with a weak low-versus-high split on top", "Dimension and group structure of the study-habit answers (369 students)")
    fig.subplots_adjust(top=0.84, left=0.07, right=0.98, bottom=0.07)
    return fig


def main() -> None:
    df = load_frame()
    items = df[HABITS]
    z = standardise(items.to_numpy(dtype=float))

    alpha = cronbach_alpha(items)
    rel = reliability(items)
    eig = eigenvalues(z)
    par = parallel_analysis(z)
    vals, vecs = np.linalg.eigh(np.corrcoef(z, rowvar=False))
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
    vecs[:, 0] *= np.sign(vecs[:, 0].sum())
    pcs = z @ vecs[:, :2]
    loadings = pd.Series(vecs[:, 0] * np.sqrt(eig[0]), index=HABITS)
    scan = cluster_scan(z)
    sl = straight_liners(df)
    groups = two_group_profile(df, z)
    comp = pd.DataFrame({"component": range(1, len(eig) + 1), "eigenvalue": eig, "parallel_p95": par, "pct_variance": 100 * eig / eig.sum()})

    section("Dhaka - structure of the 11 study habits")
    print(f"Cronbach's alpha of the 11 habits: {alpha:.3f}")
    print(rel.round(3).drop(columns="item").to_string(index=False))
    section("Principal components vs shuffled data")
    print(comp.round(3).head(5).to_string(index=False))
    section("Clusters (k-means on the 11 habits)")
    print(scan.round(3).to_string(index=False))
    section("The two groups found by k = 2")
    print(groups.round(2).to_string(index=False))
    section("Straight-lining")
    print(sl.round(3).to_string(index=False))

    section("Summary")
    n_real = int((eig > par).sum())
    print(f"Alpha {alpha:.2f}; components above the shuffled-data line: {n_real} (first explains {100 * eig[0] / eig.sum():.0f}% of the variance, second {100 * eig[1] / eig.sum():.0f}%)")
    best = scan.loc[scan.silhouette.idxmax()]
    print(f"Best k by silhouette: {int(best.k)} ({best.silhouette:.2f} vs {best.null_silhouette_p95:.2f} for a smooth spectrum with the same correlations, p={best.p_vs_smooth_spectrum:.3f}; bootstrap agreement {best.stability_ari:.2f})")
    beat = scan[scan.silhouette > scan.null_silhouette_p95].k.tolist()
    print(f"k values whose silhouette beats a smooth spectrum: {beat}; the split is mostly low versus high habit level "
          f"({groups.n.iloc[0]} vs {groups.n.iloc[1]} students, academic impact {groups.mean_academic_impact.iloc[0]:.1f} vs {groups.mean_academic_impact.iloc[1]:.1f})")  # fmt: skip
    print(f"{int(sl.n_straight_liners.iloc[0])} students ({100 * sl.n_straight_liners.iloc[0] / len(df):.1f}%) give the same answer to all 11 habits; "
          f"index vs academic impact: rho={sl.rho_index_vs_academic.iloc[0]:.2f} with them, {sl.rho_index_vs_academic.iloc[1]:.2f} without")  # fmt: skip

    save_table(rel, "habit_reliability")
    save_table(comp, "habit_components")
    save_table(scan, "habit_clusters")
    save_table(sl, "straight_lining")
    save_table(groups, "habit_two_groups")
    save_figure(plot(eig, par, loadings, pcs, df.AcademicImpact.to_numpy(), scan), "structure")


if __name__ == "__main__":
    main()
