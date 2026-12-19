"""Tests for the statistics helpers."""

import numpy as np
import pandas as pd
import pytest

from src.stats_utils import (
    cramers_v,
    cronbach_alpha,
    fdr,
    mean_ci,
    newcombe_diff_ci,
    spearman_bootstrap_ci,
    spearman_permutation_p,
    stratified_diff,
    stratified_diff_bootstrap_ci,
    stratified_permutation_p,
    wilson_ci,
)


def test_fdr_is_monotone_and_not_smaller_than_p():
    p = np.array([0.001, 0.01, 0.02, 0.04, 0.5])
    q = fdr(p)
    assert (q >= p - 1e-12).all()
    assert (q <= 1).all()
    assert (np.diff(q[np.argsort(p)]) >= -1e-12).all()


def test_fdr_known_value():
    # BH on [0.01, 0.02, 0.03]: all adjusted to 0.03
    assert fdr([0.01, 0.02, 0.03]) == pytest.approx([0.03, 0.03, 0.03])


def test_cramers_v_perfect_and_none():
    perfect = pd.DataFrame([[10, 0], [0, 10]])
    independent = pd.DataFrame([[10, 10], [10, 10]])
    assert cramers_v(perfect) == pytest.approx(1.0)
    assert cramers_v(independent) == pytest.approx(0.0)


def test_cronbach_alpha_identical_items_is_one():
    base = np.array([1, 2, 3, 4, 5, 2, 3, 1])
    items = pd.DataFrame({"a": base, "b": base, "c": base})
    assert cronbach_alpha(items) == pytest.approx(1.0)


def test_cronbach_alpha_independent_items_is_low():
    rng = np.random.default_rng(0)
    items = pd.DataFrame(rng.normal(size=(500, 5)))
    assert cronbach_alpha(items) < 0.2


def test_wilson_ci_contains_estimate_and_stays_in_unit_interval():
    lo, hi = wilson_ci(0, 10)
    assert 0 <= lo <= hi <= 1
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi
    assert wilson_ci(5, 0)[0] != wilson_ci(5, 0)[0]  # NaN when n == 0


def test_newcombe_ci_brackets_difference_and_is_antisymmetric():
    lo, hi = newcombe_diff_ci(60, 100, 40, 100)
    assert lo < 0.20 < hi
    lo2, hi2 = newcombe_diff_ci(40, 100, 60, 100)
    assert (lo2, hi2) == pytest.approx((-hi, -lo))


def test_newcombe_ci_excludes_zero_for_clear_difference():
    lo, _ = newcombe_diff_ci(90, 100, 10, 100)
    assert lo > 0


def test_spearman_permutation_p_detects_signal_and_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    assert spearman_permutation_p(x, x + rng.normal(scale=0.3, size=200)) < 0.01
    assert spearman_permutation_p(x, rng.normal(size=200)) > 0.05


def test_spearman_permutation_p_is_reproducible():
    x = np.arange(30)
    y = np.arange(30)[::-1] + np.random.default_rng(2).normal(size=30)
    assert spearman_permutation_p(x, y, seed=3) == spearman_permutation_p(x, y, seed=3)


def test_spearman_bootstrap_ci_brackets_true_rho():
    rng = np.random.default_rng(4)
    x = rng.normal(size=300)
    y = x + rng.normal(size=300)
    lo, hi = spearman_bootstrap_ci(x, y, n_boot=500)
    assert 0 < lo < hi < 1


def test_mean_ci():
    m, lo, hi = mean_ci([1, 2, 3, 4, 5])
    assert m == 3
    assert lo < 3 < hi
    assert np.isnan(mean_ci([7])[1])


def test_stratified_diff_removes_confounding():
    # Group 1 is mostly in the high-y stratum, but inside each stratum it has no effect.
    strata = np.array([0] * 10 + [1] * 10)
    y = np.array([1.0] * 10 + [5.0] * 10)
    g = np.array([1] * 2 + [0] * 8 + [1] * 8 + [0] * 2)
    assert stratified_diff(y, g, strata) == pytest.approx(0.0)
    assert y[g == 1].mean() - y[g == 0].mean() > 2  # the raw difference is large


def test_stratified_diff_skips_strata_without_both_groups():
    strata = np.array([0, 0, 0, 1, 1])
    y = np.array([1.0, 2.0, 3.0, 9.0, 9.0])
    g = np.array([1, 0, 0, 1, 1])  # stratum 1 has no group 0
    assert stratified_diff(y, g, strata) == pytest.approx(-1.5)


def test_stratified_permutation_p_detects_effect_and_noise():
    rng = np.random.default_rng(0)
    strata = rng.integers(0, 2, 200)
    g = rng.integers(0, 2, 200)
    effect = g * 1.5 + rng.normal(size=200)
    assert stratified_permutation_p(effect, g, strata, n_perm=500) < 0.01
    assert stratified_permutation_p(rng.normal(size=200), g, strata, n_perm=500) > 0.05


def test_stratified_diff_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(1)
    strata = rng.integers(0, 2, 200)
    g = rng.integers(0, 2, 200)
    y = g + rng.normal(size=200)
    lo, hi = stratified_diff_bootstrap_ci(y, g, strata, n_boot=300)
    assert lo < stratified_diff(y, g, strata) < hi
