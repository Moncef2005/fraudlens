import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from fraudlens.dashboard.extra_tabs import fetch_api


def make_stub_api(status=200):
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok", "database": "up", "model": "stub"}

    @app.get("/metrics")
    def metrics():
        return {"transactions": 10, "analyzed": 10, "errors": 0, "by_level": {"Faible": 8, "Modéré": 1, "Élevé": 1},
                "latency_ms": {"mean": 20.0, "p95": 40.0, "max": 60.0, "sample": 10}, "evaluation_on_labelled": None}

    @app.get("/alerts")
    def alerts(limit: int = 50):
        return {"total": 1, "items": [{"alert_id": 1, "transaction_id": 5, "risk_level": "Élevé", "type": "TRANSFER",
                                       "amount": 100.0, "step": 700, "creation_date": "2026-01-01T00:00:00"}]}

    return TestClient(app)


def test_fetch_api_reads_health_metrics_alerts():
    c = make_stub_api()
    out = fetch_api("", None, get=lambda url, **kw: c.get(url, **{k: v for k, v in kw.items() if k != "timeout"}))
    assert out["health"]["status"] == "ok" and out["metrics"]["transactions"] == 10 and out["alerts"]["total"] == 1


def test_fetch_api_unreachable_returns_error():
    def boom(url, **kw):
        raise ConnectionError("down")

    assert "injoignable" in fetch_api("http://x", None, get=boom)["error"]


def _combined_script():
    import numpy as np
    import pandas as pd
    from fraudlens.dashboard.extra_tabs import render_combined_tab

    rng = np.random.default_rng(0)
    n = 400
    fraud = (rng.random(n) < 0.1).astype(int)
    score = np.clip(fraud * 60 + rng.normal(20, 15, n), 0, 100)
    df = pd.DataFrame({"type_TRANSFER": 1, "type_CASH_OUT": 0, "isFraud": fraud, "risk_score": score,
                       "risk_level": np.where(score > 60, "Élevé", np.where(score > 40, "Modéré", "Faible")),
                       "score_supervised": score / 100})
    render_combined_tab(df)


def test_combined_tab_renders():
    at = AppTest.from_function(_combined_script).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Précision (niveau élevé)" in labels and "Rappel (niveau élevé)" in labels


def _combined_missing_script():
    import pandas as pd
    from fraudlens.dashboard.extra_tabs import render_combined_tab

    render_combined_tab(pd.DataFrame({"type_TRANSFER": [1], "type_CASH_OUT": [0], "isFraud": [0]}))


def test_combined_tab_without_columns_shows_hint():
    at = AppTest.from_function(_combined_missing_script).run()
    assert not at.exception and any("prepare_data" in i.value for i in at.info)


def _graph_script():
    from pathlib import Path
    from fraudlens.dashboard.extra_tabs import render_graph_tab

    render_graph_tab(Path("/nonexistent_reports"), Path("/nonexistent_figures"))


def test_graph_tab_without_files_does_not_crash():
    at = AppTest.from_function(_graph_script).run()
    assert not at.exception and len(at.info) >= 1


def _live_script():
    from fraudlens.dashboard.extra_tabs import render_live_tab

    render_live_tab()


def test_live_tab_waits_for_click():
    at = AppTest.from_function(_live_script).run()
    assert not at.exception and any("Actualiser" in i.value for i in at.info)


def test_update_alert_success_and_errors():
    app = FastAPI()
    calls = []

    @app.patch("/alerts/{alert_id}")
    def patch_alert(alert_id: int, body: dict):
        calls.append(body)
        if alert_id == 404:
            from fastapi import HTTPException
            raise HTTPException(status_code=404, detail="introuvable")
        return {"alert_id": alert_id, "alert_status": body["status"], "history": [{"new_status": body["status"]}]}

    c = TestClient(app)
    from fraudlens.dashboard.extra_tabs import update_alert

    def patcher(url, **kw):
        return c.patch(url, **{k: v for k, v in kw.items() if k != "timeout"})

    ok = update_alert("", None, 3, "confirmed", "note", "sara", patch=patcher)
    assert ok["alert_status"] == "confirmed" and calls[0] == {"status": "confirmed", "note": "note", "analyst": "sara"}
    assert "404" in update_alert("", None, 404, "confirmed", patch=patcher)["error"]

    def boom(url, **kw):
        raise ConnectionError("down")

    assert "injoignable" in update_alert("http://x", None, 1, "confirmed", patch=boom)["error"]


def test_login_api_success_and_errors():
    app = FastAPI()

    @app.post("/auth/login")
    def login(body: dict):
        from fastapi import HTTPException
        if body["password"] == "bon":
            return {"access_token": "tok", "username": body["username"], "role": "analyst"}
        raise HTTPException(status_code=429 if body["password"] == "trop" else 401, detail="x")

    c = TestClient(app)
    from fraudlens.dashboard.extra_tabs import login_api

    def poster(url, **kw):
        return c.post(url, json=kw["json"])

    assert login_api("", "sara", "bon", post=poster)["access_token"] == "tok"
    assert "invalides" in login_api("", "sara", "mauvais", post=poster)["error"]
    assert "Trop d'essais" in login_api("", "sara", "trop", post=poster)["error"]

    def boom(url, **kw):
        raise ConnectionError("down")

    assert "injoignable" in login_api("http://x", "sara", "bon", post=boom)["error"]
