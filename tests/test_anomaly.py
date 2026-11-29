import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from fraudlens.anomaly.detect import DETECTORS, fit_detectors, score_all
from fraudlens.anomaly.utils import ecdf_normalize, top_features_by_error, top_percent_metrics


def test_top_percent_metrics():
    y = np.array([0] * 95 + [1] * 5)
    scores = np.concatenate([np.linspace(0, 1, 95), np.linspace(2, 3, 5)])  # les fraudes ont les scores les plus hauts
    m5 = top_percent_metrics(y, scores, 5)
    assert m5["k"] == 5 and m5["recall"] == 1.0 and m5["precision"] == 1.0
    m10 = top_percent_metrics(y, scores, 10)
    assert m10["k"] == 10 and m10["recall"] == 1.0 and m10["precision"] == pytest.approx(0.5)


def test_ecdf_normalize_is_monotone_and_bounded():
    ref = np.linspace(0, 10, 1001)
    out = ecdf_normalize([-5, 0, 5, 10, 99], ref)
    assert (np.diff(out) >= 0).all()
    assert out.min() >= 0 and out.max() <= 1
    assert out[0] == 0 and out[-1] == 1


def test_top_features_by_error_returns_largest_errors():
    Z = np.array([[0.0, 0.0, 0.0, 0.0]])
    Z_hat = np.array([[0.1, 3.0, 0.2, 2.0]])
    res = top_features_by_error(Z, Z_hat, ["a", "b", "c", "d"], k=2)[0]
    assert [name for name, _ in res] == ["b", "d"]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_detectors_rank_injected_outliers_first():
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(3000, 6)).astype(np.float32)
    outliers = rng.normal(loc=6.0, size=(30, 6)).astype(np.float32)
    Z = np.vstack([normal, outliers])
    y = np.array([0] * 3000 + [1] * 30)

    models, times = fit_detectors(normal[:2000], normal[:2000], lof_size=1000, ae_max_iter=15)
    scores = score_all(models, Z)
    assert set(scores) == set(DETECTORS) == set(times)
    for name in DETECTORS:
        assert roc_auc_score(y, scores[name]) > 0.9, name
