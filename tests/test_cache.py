
import json

from fraudlens.api import cache


class FakeRedis:
    def __init__(self):
        self.data, self.ttl = {}, {}

    def get(self, k):
        return self.data.get(k)

    def set(self, k, v, ex=None):
        self.data[k], self.ttl[k] = v, ex


class BrokenRedis:
    def get(self, k):
        raise ConnectionError("redis down")

    def set(self, k, v, ex=None):
        raise ConnectionError("redis down")


def test_no_redis_url_computes_directly(monkeypatch):
    monkeypatch.setattr(cache, "_client", None)
    monkeypatch.delenv("REDIS_URL", raising=False)
    assert cache.cached_json("k", 5, lambda: {"a": 1}) == {"a": 1}


def test_value_is_cached_then_reused(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(cache, "_client", fake)
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    assert cache.cached_json("k", 5, compute) == {"n": 1}
    assert cache.cached_json("k", 5, compute) == {"n": 1}   # lu dans le cache : compute pas rappele
    assert len(calls) == 1 and fake.ttl["k"] == 5
    assert json.loads(fake.data["k"]) == {"n": 1}


def test_redis_failure_does_not_break(monkeypatch):
    monkeypatch.setattr(cache, "_client", BrokenRedis())
    assert cache.cached_json("k", 5, lambda: {"ok": True}) == {"ok": True}
