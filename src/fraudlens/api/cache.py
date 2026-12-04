
"""Cache Redis (cahier des charges, niveau 3) : evite de recalculer GET /metrics a chaque appel.

Active seulement si la variable REDIS_URL est definie (ex. redis://localhost:6379/0).
Si Redis est absent ou tombe en panne, l'API continue de fonctionner normalement (calcul direct, sans cache).
"""
from __future__ import annotations

import json
import os

METRICS_TTL_SECONDS = 5   # les indicateurs ont au plus 5 secondes de retard

_client = None


def get_client():
    """Client Redis (cree une fois, a la premiere utilisation) ou None si REDIS_URL n'est pas defini."""
    global _client
    if _client is None:
        url = os.getenv("REDIS_URL")
        if not url:
            return None
        try:
            import redis

            _client = redis.Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5, decode_responses=True)
        except Exception:  # noqa: BLE001
            return None
    return _client


def cached_json(key: str, ttl: int, compute):
    """Renvoie la valeur en cache si elle existe, sinon l'appelle compute(), la met en cache ttl secondes et la renvoie."""
    client = get_client()
    if client is not None:
        try:
            hit = client.get(key)
            if hit is not None:
                return json.loads(hit)
        except Exception:  # noqa: BLE001
            pass
    value = compute()
    if client is not None:
        try:
            client.set(key, json.dumps(value, default=str), ex=ttl)
        except Exception:  # noqa: BLE001
            pass
    return value
