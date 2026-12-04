import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraudlens.api import auth
from fraudlens.api.db import Base
from fraudlens.api.main import create_app

_spec = importlib.util.spec_from_file_location("_api_test_helpers", Path(__file__).with_name("test_api.py"))
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
FakeScorer, tx, make_engine_for, PARAMS = _helpers.FakeScorer, _helpers.tx, _helpers.make_engine_for, _helpers.PARAMS


@pytest.fixture(params=PARAMS)
def client(request, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_JWT_SECRET", "test-secret-" + "x" * 32)
    monkeypatch.setenv("FRAUDLENS_ADMIN_USER", "Boss")
    monkeypatch.setenv("FRAUDLENS_ADMIN_PASSWORD", "admin-pass-123")
    monkeypatch.delenv("FRAUDLENS_API_KEY", raising=False)
    monkeypatch.delenv("FRAUDLENS_AUTH", raising=False)
    auth._failures.clear()
    eng = make_engine_for(request.param)
    Base.metadata.drop_all(eng)
    with TestClient(create_app(engine=eng, scorer=FakeScorer())) as c:
        yield c
    Base.metadata.drop_all(eng)
    eng.dispose()


def login(client, username, password):
    return client.post("/auth/login", json={"username": username, "password": password})


def bearer(client, username, password):
    return {"Authorization": "Bearer " + login(client, username, password).json()["access_token"]}


def test_password_hashing():
    h = auth.hash_password("secret-pass-1")
    assert h != "secret-pass-1" and "secret-pass-1" not in h
    assert auth.verify_password("secret-pass-1", h) and not auth.verify_password("other-pass-1", h)
    assert h != auth.hash_password("secret-pass-1")          # sel aleatoire
    assert not auth.verify_password("x", "format-invalide")


def test_bootstrap_admin_login_and_me(client):
    r = login(client, "BOSS", "admin-pass-123")               # insensible a la casse
    assert r.status_code == 200 and r.json()["role"] == "admin" and r.json()["token_type"] == "bearer"
    me = client.get("/auth/me", headers=bearer(client, "boss", "admin-pass-123")).json()
    assert me["username"] == "boss" and me["role"] == "admin"
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer faux.jeton.ici"}).status_code == 401


def test_bad_credentials_and_lockout(client):
    assert login(client, "boss", "mauvais-mot-de-passe").status_code == 401
    assert login(client, "inconnu", "mauvais-mot-de-passe").status_code == 401
    for _ in range(4):
        login(client, "boss", "mauvais-mot-de-passe")
    assert login(client, "boss", "admin-pass-123").status_code == 429     # verrouille apres 5 echecs


def test_only_admin_manages_users(client):
    admin = bearer(client, "boss", "admin-pass-123")
    assert client.post("/users", json={"username": "sara", "password": "sara-pass-123"}).status_code == 401
    r = client.post("/users", json={"username": "Sara", "password": "sara-pass-123", "role": "analyst"}, headers=admin)
    assert r.status_code == 201 and r.json()["username"] == "sara" and "password" not in str(r.json())
    assert client.post("/users", json={"username": "sara", "password": "sara-pass-123"}, headers=admin).status_code == 409
    assert client.post("/users", json={"username": "ab", "password": "sara-pass-123"}, headers=admin).status_code == 422
    assert client.post("/users", json={"username": "paul", "password": "court"}, headers=admin).status_code == 422
    analyst = bearer(client, "sara", "sara-pass-123")
    assert client.post("/users", json={"username": "paul", "password": "paul-pass-123"}, headers=analyst).status_code == 403
    assert client.get("/users", headers=analyst).status_code == 403
    assert [u["username"] for u in client.get("/users", headers=admin).json()["items"]] == ["boss", "sara"]


def test_last_admin_is_protected_and_deactivation_blocks_login(client):
    admin = bearer(client, "boss", "admin-pass-123")
    boss_id = client.get("/auth/me", headers=admin).json()["user_id"]
    assert client.patch(f"/users/{boss_id}", json={"is_active": False}, headers=admin).status_code == 409
    assert client.patch(f"/users/{boss_id}", json={"role": "analyst"}, headers=admin).status_code == 409
    sara = client.post("/users", json={"username": "sara", "password": "sara-pass-123"}, headers=admin).json()
    token_headers = bearer(client, "sara", "sara-pass-123")
    assert client.patch(f"/users/{sara['user_id']}", json={"is_active": False}, headers=admin).status_code == 200
    assert login(client, "sara", "sara-pass-123").status_code == 401
    assert client.get("/auth/me", headers=token_headers).status_code == 401      # un jeton deja emis ne marche plus
    assert client.patch("/users/999", json={"is_active": False}, headers=admin).status_code == 404


def test_login_required_mode_protects_routes_and_records_analyst(client, monkeypatch):
    admin = bearer(client, "boss", "admin-pass-123")
    client.post("/users", json={"username": "sara", "password": "sara-pass-123"}, headers=admin)
    assert client.post("/predict", json={"transaction": tx(1)}).json()["alert_created"]    # mode ouvert : tout passe
    monkeypatch.setenv("FRAUDLENS_AUTH", "required")
    assert client.get("/alerts").status_code == 401
    assert client.get("/alerts", headers=bearer(client, "sara", "sara-pass-123")).status_code == 200
    aid = client.get("/alerts", headers=admin).json()["items"][0]["alert_id"]
    assert client.patch(f"/alerts/{aid}", json={"status": "confirmed"}).status_code == 401
    r = client.patch(f"/alerts/{aid}", json={"status": "confirmed", "analyst": "usurpateur"}, headers=bearer(client, "sara", "sara-pass-123"))
    assert r.status_code == 200 and r.json()["history"][0]["changed_by"] == "sara"     # le nom vient du jeton, pas du corps
    assert client.get("/health").status_code == 200                                    # /health reste public


def test_api_key_for_programs_still_works(client, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_AUTH", "required")
    monkeypatch.setenv("FRAUDLENS_API_KEY", "cle-programmes")
    assert client.post("/predict", json={"transaction": tx(1)}).status_code == 401
    assert client.post("/predict", json={"transaction": tx(1)}, headers={"X-API-Key": "mauvaise"}).status_code == 401
    assert client.post("/predict", json={"transaction": tx(1)}, headers={"X-API-Key": "cle-programmes"}).status_code == 200
    aid = client.get("/alerts", headers={"X-API-Key": "cle-programmes"}).json()["items"][0]["alert_id"]
    # une cle d'API seule ne permet pas de traiter une alerte : il faut une identite
    assert client.patch(f"/alerts/{aid}", json={"status": "confirmed"}, headers={"X-API-Key": "cle-programmes"}).status_code == 401
