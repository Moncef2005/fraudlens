import numpy as np
import pytest

from fraudlens.explain.shap_utils import compute_shap_values, positive_class_values, top_contributions


def make_data(n=800, p=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=n) > 1.0).astype(int)  # seule la variable 0 est informative
    return X, y


def test_positive_class_values_shapes():
    a, b = np.zeros((4, 3)), np.ones((4, 3))
    assert positive_class_values([a, b]).sum() == 12  # ancienne sortie : liste de 2 matrices
    assert positive_class_values(np.stack([a, b], axis=2)).sum() == 12  # nouvelle sortie : 3D
    assert positive_class_values(b).shape == (4, 3)  # deja 2D


def test_top_contributions_sorted_by_absolute_value():
    res = top_contributions([0.1, -2.0, 0.5, 3.0], [1, 2, 3, 4], ["a", "b", "c", "d"], k=3)
    assert [r["feature"] for r in res] == ["d", "b", "c"]
    assert res[0]["effect"] == "augmente le risque" and res[1]["effect"] == "diminue le risque"
    assert res[1]["value"] == 2.0


def test_lightgbm_native_shap_is_additive_and_finds_signal():
    lgb = pytest.importorskip("lightgbm")
    X, y = make_data()
    model = lgb.LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(X, y)
    contrib = model.predict(X, pred_contrib=True)
    assert np.allclose(contrib.sum(axis=1), model.predict(X, raw_score=True), atol=1e-4)  # additivite
    values, unit, method = compute_shap_values(model, X)
    assert values.shape == X.shape and unit == "log-odds" and "LightGBM" in method
    assert int(np.argmax(np.abs(values).mean(axis=0))) == 0


def test_xgboost_native_shap_is_additive_and_finds_signal():
    xgb = pytest.importorskip("xgboost")
    X, y = make_data()
    model = xgb.XGBClassifier(n_estimators=30, tree_method="hist", random_state=0).fit(X, y)
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    assert np.allclose(contrib.sum(axis=1), model.predict(X, output_margin=True), atol=1e-3)
    values, unit, method = compute_shap_values(model, X)
    assert values.shape == X.shape and unit == "log-odds" and "XGBoost" in method
    assert int(np.argmax(np.abs(values).mean(axis=0))) == 0


def test_random_forest_uses_shap_package():
    pytest.importorskip("shap")
    from sklearn.ensemble import RandomForestClassifier

    X, y = make_data(n=400)
    model = RandomForestClassifier(n_estimators=20, max_depth=5, random_state=0).fit(X, y)
    values, unit, method = compute_shap_values(model, X[:100])
    assert values.shape == (100, X.shape[1]) and unit == "probabilite"
    assert int(np.argmax(np.abs(values).mean(axis=0))) == 0
