"""Small statistics helpers used by the EDA (no plotting here)."""

import numpy as np
import pandas as pd
from scipy import stats


def fdr(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    return stats.false_discovery_control(np.asarray(p_values, dtype=float), method="bh")


def cramers_v(table: pd.DataFrame) -> float:
    """Cramér's V effect size (0 = no association, 1 = perfect) for a contingency table."""
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


def cronbach_alpha(items: pd.DataFrame) -> float:
    """Internal consistency of a set of items (rows = respondents, columns = items)."""
    k = items.shape[1]
    item_var = items.var(ddof=1).sum()
    total_var = items.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def spearman_bootstrap_ci(x, y, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval for Spearman's rho."""
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    n = len(x)
    rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rhos.append(stats.spearmanr(x[idx], y[idx])[0])
    lo, hi = np.nanpercentile(rhos, [2.5, 97.5])
    return float(lo), float(hi)


def spearman_permutation_p(x, y, n_perm: int = 5000, seed: int = 0) -> float:
    """Two-sided permutation p-value for Spearman's rho (better than the asymptotic p for small n)."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    zx = (rx - rx.mean()) / rx.std()
    zy = (ry - ry.mean()) / ry.std()
    observed = abs((zx * zy).mean())
    rng = np.random.default_rng(seed)
    shuffled = rng.permuted(np.tile(zy, (n_perm, 1)), axis=1)
    perm = np.abs((shuffled * zx).mean(axis=1))
    return float((1 + (perm >= observed - 1e-12).sum()) / (n_perm + 1))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(centre - half), float(centre + half)


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Newcombe (hybrid score) 95% CI for the difference of two proportions p1 - p2."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    lo = (p1 - p2) - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = (p1 - p2) + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return float(lo), float(hi)


def mean_ci(values, z_level: float = 0.95) -> tuple[float, float, float]:
    """Mean and t-based confidence interval."""
    v = np.asarray(values, dtype=float)
    m = v.mean()
    if len(v) < 2:
        return float(m), float("nan"), float("nan")
    half = stats.t.ppf((1 + z_level) / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - half), float(m + half)


def stratified_diff(y, g, strata) -> float:
    """Mean of y for g == 1 minus g == 0, computed inside each stratum and averaged by stratum size.

    Strata that lack one of the two groups are skipped. Used to compare groups while holding
    another factor (for example home country) fixed.
    """
    y, g, strata = np.asarray(y, dtype=float), np.asarray(g), np.asarray(strata)
    num = den = 0.0
    for value in np.unique(strata):
        m = strata == value
        a, b = y[m & (g == 1)], y[m & (g == 0)]
        if len(a) == 0 or len(b) == 0:
            continue
        num += m.sum() * (a.mean() - b.mean())
        den += m.sum()
    return float(num / den) if den else float("nan")


def stratified_permutation_p(y, g, strata, n_perm: int = 3000, seed: int = 0) -> float:
    """Two-sided permutation p-value for `stratified_diff` (group labels shuffled inside strata)."""
    y, g, strata = np.asarray(y, dtype=float), np.asarray(g).copy(), np.asarray(strata)
    observed = abs(stratified_diff(y, g, strata))
    if np.isnan(observed):
        return float("nan")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == v) for v in np.unique(strata)]
    hits = 0
    for _ in range(n_perm):
        shuffled = g.copy()
        for ix in groups:
            shuffled[ix] = rng.permutation(g[ix])
        if abs(stratified_diff(y, shuffled, strata)) >= observed - 1e-12:
            hits += 1
    return (1 + hits) / (n_perm + 1)


def stratified_diff_bootstrap_ci(y, g, strata, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap CI for `stratified_diff`."""
    y, g, strata = np.asarray(y, dtype=float), np.asarray(g), np.asarray(strata)
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(stratified_diff(y[i], g[i], strata[i]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
