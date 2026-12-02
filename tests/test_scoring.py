import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from fraudlens.features.build import FEATURE_COLUMNS
from fraudlens.scoring.engine import (
    BEHAVIOR_FLAGS,
    RiskScorer,
    assign_level,
    behavior_score,
    combine,
    platt,
    to_logit,
)
from fraudlens.scoring.fit_scoring import choose_weights, weight_grid


def test_weight_grid_sums_to_one():
    grid = weight_grid(0.1)
    assert len(grid) == 66
    assert all(abs(w["supervised"] + w["anomaly"] + w["behavior"] - 1.0) < 1e-9 for w in grid)


def test_choose_weights_keeps_supervised_when_it_is_already_perfect():
    y = np.array([0] * 980 + [1] * 20)
    sup = np.concatenate([np.linspace(0, 0.9, 980), np.linspace(0.95, 1.0, 20)])  # classement parfait
    rng = np.random.default_rng(0)
    chosen, table, only_sup = choose_weights(y, sup, rng.random(1000), rng.random(1000))
    assert chosen == {"supervised": 1.0, "anomaly": 0.0, "behavior": 0.0}
    assert only_sup == pytest.approx(1.0)
    assert len(table) == 66


def test_choose_weights_uses_a_complementary_signal():
    rng = np.random.default_rng(1)
    y = (rng.random(4000) < 0.05).astype(int)
    sup = np.argsort(np.argsort(0.8 * y + rng.normal(size=4000))) / 4000  # signal partiel
    anom = np.argsort(np.argsort(0.8 * y + rng.normal(size=4000))) / 4000  # autre signal partiel, independant
    chosen, _, only_sup = choose_weights(y, sup, anom, rng.random(4000))
    assert chosen["anomaly"] > 0
    assert abs(sum(chosen.values()) - 1.0) < 1e-9


def test_logit_platt_and_levels():
    assert np.isfinite(to_logit([0.0, 1.0])).all()
    p = platt(np.array([0.1, 0.5, 0.9, 0.999]), coef=1.0, intercept=-2.0)
    assert (np.diff(p) > 0).all() and p.min() > 0 and p.max() < 1
    assert assign_level([0.1, 0.6, 0.95], thr_high=0.9, thr_moderate=0.5).tolist() == ["Faible", "Modéré", "Élevé"]
    w = {"supervised": 0.5, "anomaly": 0.3, "behavior": 0.2}
    assert combine([1.0], [0.0], [1.0], w)[0] == pytest.approx(0.7)


def test_behavior_score_is_share_of_flags():
    df = pd.DataFrame({f: [0, 1, 1] for f in BEHAVIOR_FLAGS})
    df.loc[1, BEHAVIOR_FLAGS[0]] = 0
    assert behavior_score(df).tolist() == [0.0, 0.75, 1.0]


class FakeModel:
    def predict_proba(self, X):
        p = np.clip(0.05 + 0.9 * X[:, FEATURE_COLUMNS.index("orig_emptied")], 0, 1)
        return np.column_stack([1 - p, p])


class FakeDetector:
    def score_samples(self, Z):
        return -np.abs(Z).sum(axis=1)

    def predict(self, Z):
        return np.zeros_like(Z)


def make_scorer() -> RiskScorer:
    rng = np.random.default_rng(0)
    scaler = StandardScaler().fit(rng.normal(size=(200, len(FEATURE_COLUMNS))))
    ref = np.linspace(-10, 10, 1001)
    anomaly = {
        "scaler": scaler,
        "models": {"Isolation Forest": FakeDetector(), "Local Outlier Factor": FakeDetector(), "Autoencoder": FakeDetector()},
        "reference_quantiles": {"Isolation Forest": ref, "Local Outlier Factor": ref, "Autoencoder": np.linspace(0, 10, 1001)},
    }
    config = {
        "weights": {"supervised": 0.6, "anomaly": 0.2, "behavior": 0.2},
        "calibration": {"coef": 1.0, "intercept": -3.0},
        "thresholds": {"combined_high": 0.8, "combined_moderate": 0.5},
        "reference": {"supervised": np.linspace(0, 1, 1001).tolist(), "behavior": np.linspace(0, 1, 1001).tolist()},
    }
    return RiskScorer(config, {"model": FakeModel()}, anomaly)


def test_risk_scorer_scores_only_risk_types():
    feats = pd.DataFrame(0.0, index=range(4), columns=FEATURE_COLUMNS)
    feats["type_TRANSFER"] = [1, 1, 0, 0]
    feats["type_CASH_IN"] = [0, 0, 1, 0]
    feats["type_PAYMENT"] = [0, 0, 0, 1]
    feats["orig_emptied"] = [1, 0, 1, 1]
    out = make_scorer().score(feats)
    assert {"supervised", "anomaly", "behavior", "combined", "risk_score", "level"} <= set(out.columns)
    assert out.loc[[2, 3], "risk_score"].tolist() == [0.0, 0.0]  # types non notes
    assert out.loc[[2, 3], "level"].tolist() == ["Faible", "Faible"]
    assert ((out["risk_score"] >= 0) & (out["risk_score"] <= 100)).all()
    assert out.loc[0, "combined"] > out.loc[1, "combined"]  # compte vide : plus suspect
    assert out.loc[0, "risk_score"] > out.loc[1, "risk_score"]
