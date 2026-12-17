"""ODDEA: which apps are used together, and do student "app profiles" differ in GPA?

Part 1: pairs of apps that are used together more (or less) often than chance (phi coefficient).
Part 2: students are grouped by the set of apps they use (k-means on the 0/1 app columns; k is
        chosen by silhouette among groups of at least 10 students). Each group is described by its typical apps, its share of Myanmar students and
        its GPA bands. The GPA comparison is repeated inside Myanmar only.

Run with:  python -m src.oddea.app_clusters
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.oddea.data import app_name, load_oddea, save_figure, save_table, section
from src.plots import GPA_LEVELS, HEAT, INK, INK_2, RAMP3, SURFACE, _stack, _title

MIN_USERS = 15
K_RANGE = range(2, 7)
MIN_CLUSTER = 10


def app_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith("app_") and df[c].sum() >= MIN_USERS]
    x = df[cols].astype(int)
    x.columns = [app_name(c) for c in cols]
    return x


def app_pairs(x: pd.DataFrame) -> pd.DataFrame:
    rows = []
    names = list(x.columns)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            table = pd.crosstab(x[a], x[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
            both = int(table.loc[1, 1])
            phi = float(np.corrcoef(x[a], x[b])[0, 1])
            rows.append({"app_a": a, "app_b": b, "both": both, "phi": phi, "p": stats.fisher_exact(table)[1]})
    return pd.DataFrame(rows).sort_values("phi", ascending=False).reset_index(drop=True)


def cluster_students(x: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    data = x.to_numpy().astype(float)
    rows, labels_by_k = [], {}
    for k in K_RANGE:
        labels = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(data)
        labels_by_k[k] = labels
        rows.append({"k": k, "silhouette": silhouette_score(data, labels), "smallest_cluster": int(np.bincount(labels).min())})
    quality = pd.DataFrame(rows)
    ok = quality[quality.smallest_cluster >= MIN_CLUSTER]
    best_k = int(ok.loc[ok.silhouette.idxmax(), "k"]) if len(ok) else int(quality.loc[quality.silhouette.idxmax(), "k"])
    return labels_by_k[best_k], quality.assign(chosen=quality.k == best_k)


def describe_clusters(df: pd.DataFrame, x: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    order = pd.Series(x.sum(axis=1).to_numpy()).groupby(labels).mean().sort_values().index.tolist()
    rank = {lab: i + 1 for i, lab in enumerate(order)}
    cluster = pd.Series([rank[v] for v in labels], index=df.index, name="cluster")
    rows = []
    for c in sorted(cluster.unique()):
        m = cluster == c
        lift = (x[m].mean() - x.mean()).sort_values(ascending=False)
        top = ", ".join(f"{a} {100 * x.loc[m, a].mean():.0f}%" for a in lift.index[:4])
        rows.append(
            {
                "cluster": c, "n": int(m.sum()), "mean_apps": x[m].sum(axis=1).mean(),
                "pct_myanmar": 100 * df.is_myanmar[m].mean(), "most_typical_apps": top,
                "pct_below_300": 100 * df.low_gpa[m].mean(), "pct_300_350": 100 * (df.gpa[m] == 1).mean(),
                "pct_above_350": 100 * df.high_gpa[m].mean(), "mean_gpa_band": df.gpa[m].mean(),
            }
        )
    return pd.DataFrame(rows), cluster


def plot(x: pd.DataFrame, cluster: pd.Series, profile: pd.DataFrame):
    clusters = profile.cluster.tolist()
    prevalence = pd.DataFrame({c: 100 * x[cluster == c].mean() for c in clusters})
    prevalence = prevalence.loc[prevalence.mean(axis=1).sort_values(ascending=False).index]
    fig = plt.figure(figsize=(11, 0.3 * len(prevalence) + 2.4))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.1], wspace=0.55)
    a1, a2 = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1])

    im = a1.imshow(prevalence.to_numpy(), aspect="auto", cmap=HEAT, vmin=0, vmax=100)
    a1.set_yticks(range(len(prevalence)), prevalence.index)
    a1.set_xticks(range(len(clusters)), [f"Group {c}\n(n={n})" for c, n in zip(clusters, profile.n)])
    a1.xaxis.tick_top()
    a1.tick_params(length=0)
    for sp in a1.spines.values():
        sp.set_visible(False)
    for i in range(prevalence.shape[0]):
        for j in range(prevalence.shape[1]):
            v = prevalence.iat[i, j]
            a1.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if v > 55 else INK)

    pct = profile[["pct_below_300", "pct_300_350", "pct_above_350"]].to_numpy()
    _stack(a2, pct, RAMP3, [f"Group {c}  ({m:.0f}% Myanmar)" for c, m in zip(clusters, profile.pct_myanmar)], min_label=5)
    a2.legend(handles=[Patch(facecolor=c, edgecolor=SURFACE, label=n) for c, n in zip(RAMP3, GPA_LEVELS)], ncol=3,
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, labelcolor=INK_2, handlelength=1.2,
              columnspacing=1.0)  # fmt: skip
    fig.subplots_adjust(top=1 - 1.0 / fig.get_figheight(), left=0.1, right=0.97)
    _title(fig, "Students grouped by the apps they use", "Left: % of each group using each app. Right: GPA band. Groups come from clustering and are numbered from fewest to most apps")  # fmt: skip
    return fig


def main() -> None:
    df = load_oddea()
    x = app_matrix(df)
    pairs = app_pairs(x)

    section("ODDEA - apps used together")
    print(f"{x.shape[1]} apps with at least {MIN_USERS} users")
    print("Most often used together (phi):")
    print(pairs.head(10).round(3).to_string(index=False))
    print("Least often used together:")
    print(pairs.tail(6).round(3).to_string(index=False))

    labels, quality = cluster_students(x)
    profile, cluster = describe_clusters(df, x, labels)

    section("Student app profiles")
    print(quality.round(3).to_string(index=False))
    print(profile.round(1).to_string(index=False))
    groups = [df.gpa[cluster == c] for c in profile.cluster]
    h, p = stats.kruskal(*groups)
    print(f"GPA differs between groups: Kruskal-Wallis H={h:.2f}, p={p:.3f}")
    mm = df.is_myanmar == 1
    inside = [df.gpa[mm & (cluster == c)] for c in profile.cluster if (mm & (cluster == c)).sum() >= 5]
    if len(inside) >= 2:
        h2, p2 = stats.kruskal(*inside)
        print(f"Inside Myanmar only: H={h2:.2f}, p={p2:.3f}")
    rho, p3 = stats.spearmanr(df.n_apps, df.gpa)
    print(f"Number of apps vs GPA: rho={rho:.2f}, p={p3:.3f}")
    chosen = quality[quality.chosen].iloc[0]
    print(f"Chosen k={int(chosen.k)} (silhouette {chosen.silhouette:.2f}; below ~0.25 means weak structure)")

    save_table(pairs, "app_pairs")
    save_table(quality, "app_cluster_quality")
    save_table(profile, "app_cluster_profiles")
    save_figure(plot(x, cluster, profile), "app_clusters")


if __name__ == "__main__":
    main()
