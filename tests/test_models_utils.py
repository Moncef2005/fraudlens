import numpy as np
import pytest

from fraudlens.features.build import FEATURE_COLUMNS
from fraudlens.models.metrics import best_f1_threshold, compute_metrics
from fraudlens.models.transforms import MONEY_IDX, signed_log_money


def test_compute_metrics_known_example():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.35, 0.8]
    m = compute_metrics(y, scores, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 0, 1, 2)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(0.0)
    assert m["fnr"] == pytest.approx(0.5)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["pr_auc"] == pytest.approx(0.8333, abs=1e-3)
    assert m["prevalence"] == pytest.approx(0.5)


def test_best_f1_threshold_separates_perfectly():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    thr = best_f1_threshold(y, scores)
    assert 0.2 < thr <= 0.8
    assert compute_metrics(y, scores, thr)["f1"] == pytest.approx(1.0)


def test_metrics_single_class_does_not_crash():
    m = compute_metrics([0, 0, 0], [0.1, 0.2, 0.3], threshold=0.5)
    assert np.isnan(m["pr_auc"]) and np.isnan(m["roc_auc"])
    assert m["recall"] == 0.0


def test_signed_log_only_changes_monetary_columns():
    X = np.zeros((2, len(FEATURE_COLUMNS)), dtype=np.float32)
    X[0, :] = 5.0
    X[1, :] = 5.0
    X[1, MONEY_IDX[-1]] = -1000.0  # err_dest negatif
    out = signed_log_money(X)
    other = [j for j in range(len(FEATURE_COLUMNS)) if j not in MONEY_IDX]
    assert np.allclose(out[:, other], X[:, other])
    assert out[0, MONEY_IDX[0]] == pytest.approx(np.log1p(5.0), rel=1e-5)
    assert out[1, MONEY_IDX[-1]] == pytest.approx(-np.log1p(1000.0), rel=1e-5)
    assert X[1, MONEY_IDX[-1]] == -1000.0  # l'entree n'est pas modifiee
