
import numpy as np
import pandas as pd

from fraudlens.monitoring.drift import PSI_HIGH, compare, psi, verdict


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=20000)
    assert psi(x, x.copy()) < 1e-6


def test_psi_same_distribution_is_small():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(size=20000), rng.normal(size=20000)) < 0.05


def test_psi_detects_shift():
    rng = np.random.default_rng(2)
    assert psi(rng.normal(size=20000), rng.normal(2.0, 1.0, size=20000)) > PSI_HIGH


def test_psi_binary_variable_and_constant():
    ref = np.array([0] * 900 + [1] * 100)
    assert psi(ref, np.array([0] * 900 + [1] * 100)) < 1e-6
    assert psi(ref, np.array([0] * 300 + [1] * 700)) > PSI_HIGH
    assert np.isfinite(psi(np.zeros(100), np.zeros(100)))


def test_compare_and_verdict():
    rng = np.random.default_rng(3)
    a = pd.DataFrame({"x": rng.normal(size=5000), "y": rng.normal(size=5000)})
    b = pd.DataFrame({"x": rng.normal(size=5000), "y": rng.normal(3, 1, size=5000)})
    res = compare(a, b, ["x", "y"]).set_index("variable")
    assert res.loc["x", "verdict"] == "stable"
    assert res.loc["y", "verdict"] == "derive forte"
    assert verdict(float("nan")) == "n/a"
