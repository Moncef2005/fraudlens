import numpy as np
import pytest

pytest.importorskip("imblearn")

from fraudlens.models.imbalance import RATIO, resample  # noqa: E402


def make_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1020, 6)).astype(np.float32)
    y = np.array([0] * 1000 + [1] * 20, dtype=np.int8)
    return X, y


def test_weights_and_none_do_not_change_data():
    X, y = make_data()
    for kind in ("none", "weights"):
        Xr, yr = resample(kind, X, y, seed=0)
        assert len(yr) == len(y) and int(yr.sum()) == 20


def test_undersampling_reduces_majority():
    X, y = make_data()
    Xr, yr = resample("under", X, y, seed=0)
    assert int(yr.sum()) == 20
    assert int((yr == 0).sum()) == round(20 / RATIO)  # 200 normales


def test_oversampling_and_smote_increase_minority():
    X, y = make_data()
    for kind in ("over", "smote"):
        Xr, yr = resample(kind, X, y, seed=0)
        assert int((yr == 0).sum()) == 1000
        assert int(yr.sum()) == round(1000 * RATIO)  # 100 fraudes
        assert Xr.dtype == np.float32


def test_unknown_strategy_raises():
    X, y = make_data()
    with pytest.raises(ValueError):
        resample("inconnue", X, y, seed=0)
