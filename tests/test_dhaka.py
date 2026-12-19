"""Tests for the pure helper functions of src/dhaka and a smoke test that every module imports."""

import importlib
import pkgutil

import numpy as np
import pandas as pd
import pytest

import src.dhaka
from src.dhaka.data import partial_spearman
from src.dhaka.demographics import rank_biserial
from src.dhaka.duplicates import fit_truncated_poisson
from src.dhaka.mediation import effects
from src.dhaka.robustness import min_detectable_rho
from src.dhaka.run_all import ANALYSES
from src.dhaka.structure import single_spectrum


def test_every_dhaka_module_imports_and_run_all_lists_them():
    names = [m.name.rsplit(".", 1)[1] for m in pkgutil.iter_modules(src.dhaka.__path__, "src.dhaka.")]
    for name in names:
        importlib.import_module(f"src.dhaka.{name}")
    analyses = set(names) - {"data", "run_all"}
    assert analyses == set(ANALYSES)
    for name in ANALYSES:
        assert callable(importlib.import_module(f"src.dhaka.{name}").main)


def test_partial_spearman_removes_a_common_cause():
    rng = np.random.default_rng(0)
    z = rng.normal(size=600)
    x, y = z + rng.normal(scale=0.5, size=600), z + rng.normal(scale=0.5, size=600)
    assert np.corrcoef(x, y)[0, 1] > 0.6
    assert abs(partial_spearman(x, y, pd.DataFrame({"z": z}))) < 0.1


def test_rank_biserial_extremes_and_sign():
    a, b = np.array([5, 6, 7]), np.array([1, 2, 3])
    assert rank_biserial(a, b) == pytest.approx(1.0)
    assert rank_biserial(b, a) == pytest.approx(-1.0)
    assert rank_biserial(a, a) == pytest.approx(0.0)


def test_truncated_poisson_recovers_lambda_and_group_count():
    rng = np.random.default_rng(1)
    counts = rng.poisson(4.0, size=20000)
    observed = counts[counts > 0]
    lam, n_hat = fit_truncated_poisson(observed)
    assert lam == pytest.approx(4.0, abs=0.1)
    assert n_hat == pytest.approx(20000, rel=0.02)


def test_mediation_effects_add_up_for_a_pure_mediator():
    rng = np.random.default_rng(2)
    n = 5000
    x = rng.normal(size=n)
    m = 0.8 * x + rng.normal(scale=0.5, size=n)
    y = 0.5 * m + rng.normal(scale=0.5, size=n)
    cov = rng.normal(size=(n, 2))
    e = effects(x, m, y, cov)
    assert e["total"] == pytest.approx(0.4, abs=0.05)
    assert e["direct"] == pytest.approx(0.0, abs=0.05)
    assert e["indirect"] == pytest.approx(e["total"] - e["direct"], abs=1e-6)


def test_single_spectrum_keeps_answer_shares_and_correlations():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(400, 1))
    z = np.clip(np.round(base + rng.normal(scale=0.7, size=(400, 4))), -2, 2)
    fake = single_spectrum(z, np.random.default_rng(4))
    for j in range(z.shape[1]):
        assert sorted(fake[:, j]) == sorted(z[:, j])
    assert np.corrcoef(fake, rowvar=False)[0, 1] == pytest.approx(np.corrcoef(z, rowvar=False)[0, 1], abs=0.1)


def test_min_detectable_rho_shrinks_with_sample_size():
    assert min_detectable_rho(369) == pytest.approx(0.145, abs=0.002)
    assert min_detectable_rho(57) > min_detectable_rho(369)
