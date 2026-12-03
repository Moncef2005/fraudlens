
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.pool import StaticPool

from fraudlens.api.db import AccountStat, Alert, Base, Prediction, Transaction, make_session_factory
from fraudlens.api.main import create_app
from fraudlens.api.pipeline import process_transaction, store_transaction
from fraudlens.api.schemas import TransactionIn
from fraudlens.features.build import FEATURE_COLUMNS

lgb = pytest.importorskip("lightgbm")


class FakeScorer:
    """Faux moteur de scoring : compte vide sur TRANSFER/CASH_OUT => Eleve ; gros montant => Modere."""

    def __init__(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, len(FEATURE_COLUMNS))).astype(np.float32)
        y = (X[:, FEATURE_COLUMNS.index("orig_emptied")] > 0.5).astype(int)
        self.model = lgb.LGBMClassifier(n_estimators=10, verbose=-1, random_state=0).fit(X, y)
        self.config = {"model": "fake-model"}

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        r = feats.iloc[0]
        risky = r["type_TRANSFER"] == 1 or r["type_CASH_OUT"] == 1
        if risky and r["orig_emptied"] == 1:
            level, score, sup = "Élevé", 90.0, 0.995
        elif risky and r["amount"] > 100000:
            level, score, sup = "Modéré", 40.0, 0.9
        else:
            level, score, sup = "Faible", 1.0 if risky else 0.0, 0.1 if risky else 0.0
        return pd.DataFrame([{"supervised": sup, "anomaly": 0.5, "behavior": 0.5, "combined": score / 100,
                              "risk_score": score, "level": level}])


def make_engine_for(kind: str):
    if kind == "sqlite":
        return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return create_engine(os.environ["TEST_DATABASE_URL"])


PARAMS = ["sqlite"] + (["postgres"] if os.getenv("TEST_DATABASE_URL") else [])


@pytest.fixture(params=PARAMS)
def engine(request):
    eng = make_engine_for(request.param)
    Base.metadata.drop_all(eng)
    yield eng
    Base.metadata.drop_all(eng)
    eng.dispose()


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine=engine, scorer=FakeScorer())) as c:
        yield c


def tx(tid, type_="TRANSFER", amount=500.0, old_o=500.0, new_o=0.0, dest="D1", step=10, label=None, src=None, old_d=0.0, new_d=500.0):
    return {"transaction_id": tid, "step": step, "type": type_, "amount": amount, "source_account": src or f"C{tid}",
            "destination_account": dest, "old_balance_orig": old_o, "new_balance_orig": new_o,
            "old_balance_dest": old_d, "new_balance_dest": new_d, "fraud_label": label}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "up" and body["model_loaded"] and body["model"] == "fake-model"


def test_receive_transaction_validation_and_duplicates(client):
    assert client.post("/transactions", json=tx(1)).status_code == 201
    assert client.post("/transactions", json=tx(1)).status_code == 409
    assert client.post("/transactions", json=tx(2, amount=-5)).status_code == 422
    assert client.post("/transactions", json=tx(3, type_="BITCOIN")).status_code == 422


def test_predict_creates_predictions_alert_and_explanation(client):
    r = client.post("/predict", json={"transaction": tx(10, label=1)})
    assert r.status_code == 200
    body = r.json()
    assert body["level"] == "Élevé" and body["alert_created"] and body["risk_score"] == 90.0
    assert body["explanation"]["factors"], "l'explication SHAP doit contenir des facteurs"
    assert set(body["components"]) == {"supervised", "anomaly", "behavior", "combined"}

    alerts = client.get("/alerts").json()
    assert alerts["total"] == 1 and alerts["items"][0]["transaction_id"] == 10
    assert client.get("/alerts", params={"level": "Modéré"}).json()["total"] == 0

    detail = client.get("/transactions/10").json()
    assert len(detail["predictions"]) == 3 and detail["alert"]["risk_level"] == "Élevé"

    again = client.post("/predict", json={"transaction_id": 10}).json()  # deja analysee : pas de doublon
    assert again["already_analyzed"] is True
    assert client.get("/alerts").json()["total"] == 1
    assert len(client.get("/transactions/10").json()["predictions"]) == 3


def test_predict_errors(client):
    assert client.post("/predict", json={"transaction_id": 999}).status_code == 404
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"transaction_id": 1, "transaction": tx(1)}).status_code == 422
    assert client.get("/transactions/999").status_code == 404
    assert client.get("/transactions", params={"level": "Inconnu"}).status_code == 422


def test_predict_on_unscored_type_gives_low_risk_without_alert(client):
    body = client.post("/predict", json={"transaction": tx(20, type_="PAYMENT", dest="M1")}).json()
    assert body["level"] == "Faible" and body["risk_score"] == 0.0 and body["alert_created"] is False
    assert client.get("/alerts").json()["total"] == 0


def test_list_transactions_filters_and_pagination(client):
    client.post("/predict", json={"transaction": tx(30, label=1)})
    client.post("/predict", json={"transaction": tx(31, amount=200000, old_o=900000, new_o=700000, dest="D2")})
    client.post("/predict", json={"transaction": tx(32, type_="CASH_IN", dest="D3")})
    allrows = client.get("/transactions").json()
    assert allrows["total"] == 3 and [i["transaction_id"] for i in allrows["items"]] == [32, 31, 30]
    assert client.get("/transactions", params={"level": "Élevé"}).json()["total"] == 1
    assert client.get("/transactions", params={"min_score": 30}).json()["total"] == 2
    assert len(client.get("/transactions", params={"limit": 1, "offset": 1}).json()["items"]) == 1


def test_metrics_with_labels(client):
    client.post("/predict", json={"transaction": tx(40, label=1)})  # fraude detectee
    client.post("/predict", json={"transaction": tx(41, type_="CASH_IN", dest="D5", label=0)})
    m = client.get("/metrics").json()
    assert m["transactions"] == 2 and m["analyzed"] == 2
    assert m["by_level"] == {"Faible": 1, "Modéré": 0, "Élevé": 1}
    assert m["evaluation_on_labelled"]["recall"] == 1.0 and m["evaluation_on_labelled"]["precision"] == 1.0
    assert m["latency_ms"]["mean"] >= 0 and m["errors"] == 0


def test_api_key_is_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_API_KEY", "secret")
    assert client.get("/health").status_code == 200  # /health reste ouvert
    assert client.post("/transactions", json=tx(50)).status_code == 401
    assert client.post("/transactions", json=tx(50), headers={"X-API-Key": "mauvaise"}).status_code == 401
    assert client.post("/transactions", json=tx(50), headers={"X-API-Key": "secret"}).status_code == 201


def test_predict_returns_503_without_model(engine, monkeypatch):
    from fraudlens.scoring.engine import RiskScorer

    def broken(*args, **kwargs):
        raise FileNotFoundError("modele absent")

    monkeypatch.setattr(RiskScorer, "from_artifacts", classmethod(lambda cls, *a, **k: broken()))
    with TestClient(create_app(engine=engine)) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json={"transaction": tx(60)}).status_code == 503


def test_account_history_features_use_only_the_past(engine):
    session_factory = make_session_factory(engine)
    Base.metadata.create_all(engine)
    scorer = FakeScorer()
    with session_factory() as session:
        results = []
        for tid, step in ((1, 10), (2, 14), (3, 20)):
            t = store_transaction(session, TransactionIn(**tx(tid, dest="D9", step=step)))
            results.append(process_transaction(session, scorer, t))
        f = [r["features"].iloc[0] for r in results]
        assert [int(x["dest_prev_count"]) for x in f] == [0, 1, 2]
        assert [float(x["dest_steps_since_last"]) for x in f] == [-1.0, 4.0, 6.0]
        stat = session.get(AccountStat, "D9")
        assert stat.in_count == 3 and stat.last_in_step == 20
        assert session.scalar(select(func.count()).select_from(Prediction)) == 9
        assert session.scalar(select(func.count()).select_from(Alert)) == 3
