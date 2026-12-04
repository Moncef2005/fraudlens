"""Connexion, roles et protection de l'API.

Deux facons de s'authentifier :
  - une PERSONNE (analyste, administrateur) : POST /auth/login -> jeton JWT, envoye ensuite dans l'en-tete
    "Authorization: Bearer <jeton>" ;
  - un PROGRAMME (simulateur, consommateur Kafka, test de charge) : en-tete "X-API-Key" (variable FRAUDLENS_API_KEY).

Variables d'environnement :
  FRAUDLENS_AUTH=required       exige une identification sur toutes les routes (sinon l'API reste ouverte, sauf la cle d'API
                                si FRAUDLENS_API_KEY est definie) ; traiter une alerte exige alors d'etre connecte.
  FRAUDLENS_JWT_SECRET          secret de signature des jetons (sinon un secret aleatoire est genere a chaque demarrage).
  FRAUDLENS_ADMIN_USER / FRAUDLENS_ADMIN_PASSWORD   creent le premier administrateur au demarrage s'il n'existe pas.
Roles : analyst (traite les alertes), admin (en plus : gere les utilisateurs).
Mots de passe : PBKDF2-SHA256 (200 000 iterations, sel aleatoire), jamais stockes en clair.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Literal

import jwt
from fastapi import Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from fraudlens.api.db import User

ROLES = ("analyst", "admin")
TOKEN_HOURS = 8
ITERATIONS = 200_000
MAX_FAILS, FAIL_WINDOW_S = 5, 300
_failures: dict[str, list[float]] = {}
_secret: str | None = None
_DUMMY_HASH = None


def auth_required() -> bool:
    return os.getenv("FRAUDLENS_AUTH", "").strip().lower() == "required"


def jwt_secret() -> str:
    global _secret
    env = os.getenv("FRAUDLENS_JWT_SECRET")
    if env:
        return env
    if _secret is None:
        _secret = secrets.token_hex(32)
    return _secret


# ------------------------------------------------------------------ mots de passe et jetons
def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iterations, salt_hex, digest_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def create_token(username: str, role: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=TOKEN_HOURS)
    return jwt.encode({"sub": username, "role": role, "exp": exp}, jwt_secret(), algorithm="HS256")


def decode_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, jwt_secret(), algorithms=["HS256"])
    except jwt.PyJWTError:
        return None


def _bearer(authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def user_from_request(request: Request, authorization: str | None) -> dict | None:
    """Utilisateur identifie par le jeton (et toujours actif en base), ou None."""
    token = _bearer(authorization)
    claims = decode_token(token) if token else None
    if not claims:
        return None
    with request.app.state.session_factory() as session:
        user = session.scalars(select(User).where(User.username == claims.get("sub"))).first()
        if user is None or not user.is_active:
            return None
        return {"user_id": user.user_id, "username": user.username, "role": user.role}


def check_access(request: Request, x_api_key: str | None, authorization: str | None) -> None:
    """Protection de base des routes : cle d'API (programmes) ou jeton (personnes)."""
    expected = os.getenv("FRAUDLENS_API_KEY")
    if not expected and not auth_required():
        return
    if expected and x_api_key and hmac.compare_digest(x_api_key, expected):
        return
    if user_from_request(request, authorization) is not None:
        return
    raise HTTPException(status_code=401, detail="Acces refuse : connecte-toi (Authorization: Bearer ...) ou fournis la cle d'API (X-API-Key).")


def analyst_or_open(request: Request, authorization: str | None = Header(default=None)) -> dict | None:
    """Pour traiter une alerte : si FRAUDLENS_AUTH=required, il faut etre connecte (analyste ou administrateur)."""
    user = user_from_request(request, authorization)
    if auth_required() and user is None:
        raise HTTPException(status_code=401, detail="Connexion requise pour traiter une alerte.")
    return user


def require_role(*roles: str):
    def dependency(request: Request, authorization: str | None = Header(default=None)) -> dict:
        user = user_from_request(request, authorization)
        if user is None:
            raise HTTPException(status_code=401, detail="Connexion requise.")
        if user["role"] not in roles:
            raise HTTPException(status_code=403, detail="Droits insuffisants pour cette action.")
        return user
    return dependency


# ------------------------------------------------------------------ schemas
class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128)


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)
    role: Literal["analyst", "admin"] = "analyst"


class UserUpdate(BaseModel):
    role: Literal["analyst", "admin"] | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)


def user_dict(u: User) -> dict:
    return {"user_id": u.user_id, "username": u.username, "role": u.role, "is_active": u.is_active, "created_at": u.created_at}


def _too_many_failures(username: str) -> bool:
    now = time.time()
    recent = [t for t in _failures.get(username, []) if now - t < FAIL_WINDOW_S]
    _failures[username] = recent
    return len(recent) >= MAX_FAILS


def bootstrap_admin(session_factory) -> None:
    """Cree le premier administrateur a partir des variables d'environnement, s'il n'existe pas encore."""
    name, password = os.getenv("FRAUDLENS_ADMIN_USER"), os.getenv("FRAUDLENS_ADMIN_PASSWORD")
    if not name or not password or len(password) < 8:
        return
    with session_factory() as session:
        if session.scalars(select(User).where(User.username == name.lower())).first() is None:
            session.add(User(username=name.lower(), password_hash=hash_password(password), role="admin"))
            session.commit()


# ------------------------------------------------------------------ routes
def register_auth_routes(app, get_session) -> None:
    @app.post("/auth/login")
    def login(body: LoginIn, session=Depends(get_session)):
        global _DUMMY_HASH
        name = body.username.strip().lower()
        if _too_many_failures(name):
            raise HTTPException(status_code=429, detail="Trop d'essais : reessaie dans quelques minutes.")
        user = session.scalars(select(User).where(User.username == name)).first()
        if _DUMMY_HASH is None:
            _DUMMY_HASH = hash_password("dummy-password")
        ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)  # meme duree si le compte n'existe pas
        if not (user and ok and user.is_active):
            _failures.setdefault(name, []).append(time.time())
            raise HTTPException(status_code=401, detail="Identifiants invalides.")
        _failures.pop(name, None)
        return {"access_token": create_token(user.username, user.role), "token_type": "bearer",
                "username": user.username, "role": user.role, "expires_in": TOKEN_HOURS * 3600}

    @app.get("/auth/me")
    def me(user=Depends(require_role(*ROLES))):
        return user

    @app.post("/users", status_code=201)
    def create_user(body: UserCreate, session=Depends(get_session), admin=Depends(require_role("admin"))):
        name = body.username.lower()
        if session.scalars(select(User).where(User.username == name)).first() is not None:
            raise HTTPException(status_code=409, detail=f"L'utilisateur {name} existe deja.")
        user = User(username=name, password_hash=hash_password(body.password), role=body.role)
        session.add(user)
        session.commit()
        return user_dict(user)

    @app.get("/users")
    def list_users(session=Depends(get_session), admin=Depends(require_role("admin"))):
        return {"items": [user_dict(u) for u in session.scalars(select(User).order_by(User.user_id)).all()]}

    @app.patch("/users/{user_id}")
    def update_user(user_id: int, body: UserUpdate, session=Depends(get_session), admin=Depends(require_role("admin"))):
        user = session.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail=f"Utilisateur {user_id} introuvable.")
        loses_admin = user.role == "admin" and user.is_active and (
            body.is_active is False or (body.role is not None and body.role != "admin"))
        if loses_admin:
            n_admins = session.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.is_active.is_(True)))
            if n_admins <= 1:
                raise HTTPException(status_code=409, detail="Impossible : ce serait le dernier administrateur actif.")
        if body.role is not None:
            user.role = body.role
        if body.is_active is not None:
            user.is_active = body.is_active
        if body.password is not None:
            user.password_hash = hash_password(body.password)
        session.commit()
        return user_dict(user)
