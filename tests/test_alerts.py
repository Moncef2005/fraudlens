
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraudlens.api.db import AlertHistory, Base
from fraudlens.api.main import create_app

# On reutilise le faux moteur et les aides de test_api.py, sans dependre de la facon dont pytest importe les tests.
_spec = importlib.util.spec_from_file_location("_api_test_helpers", Path(__file__).with_name("test_api.py"))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
FakeScorer, tx, make_engine_for, PARAMS = _helpers.FakeScorer, _helpers.tx, _helpers.make_engine_for, _helpers.PARAMS


@pytest.fixture(params=PARAMS)
def client(request):
    eng = make_engine_for(request.param)
    Base.metadata.drop_all(eng)
    with TestClient(create_app(engine=eng, scorer=FakeScorer())) as c:
        yield c
    Base.metadata.drop_all(eng)
    eng.dispose()


def make_alert(client, tid=1):
    assert client.post("/predict", json={"transaction": tx(tid)}).json()["alert_created"]
    return client.get("/alerts").json()["items"][0]["alert_id"]


def test_new_alert_is_open_and_listed_in_summary(client):
    make_alert(client)
    s = client.get("/alerts/summary").json()
    assert s["total"] == 1 and s["by_status"]["open"] == 1 and s["by_status"]["confirmed"] == 0


def test_patch_changes_status_and_keeps_history(client):
    aid = make_alert(client)
    r = client.patch(f"/alerts/{aid}", json={"status": "in_review", "analyst": "sara", "note": "je regarde"})
    assert r.status_code == 200 and r.json()["alert_status"] == "in_review"
    r = client.patch(f"/alerts/{aid}", json={"status": "confirmed", "note": "fraude confirmee"})
    body = r.json()
    assert body["alert_status"] == "confirmed" and len(body["history"]) == 2
    assert body["history"][0]["old_status"] == "open" and body["history"][0]["changed_by"] == "sara"
    assert body["history"][1]["old_status"] == "in_review" and body["history"][1]["note"] == "fraude confirmee"
    assert client.get("/alerts", params={"status": "confirmed"}).json()["total"] == 1
    assert client.get("/alerts", params={"status": "open"}).json()["total"] == 0


def test_get_alert_detail_and_errors(client):
    aid = make_alert(client)
    d = client.get(f"/alerts/{aid}").json()
    assert d["transaction"]["type"] == "TRANSFER" and d["history"] == []
    assert client.get("/alerts/999").status_code == 404
    assert client.patch("/alerts/999", json={"status": "confirmed"}).status_code == 404
    assert client.patch(f"/alerts/{aid}", json={"status": "bogus"}).status_code == 422
    assert client.patch(f"/alerts/{aid}", json={"status": "confirmed", "note": "x" * 501}).status_code == 422


def test_history_table_is_dropped_with_the_others(client):
    make_alert(client)
    assert AlertHistory.__tablename__ in Base.metadata.tables
