
"""Test de charge de l'API (cahier des charges, niveau 3 : tests de performance).

Envoie des transactions SYNTHETIQUES a POST /predict avec plusieurs clients en parallele (1, 2, 4, 8...) et mesure :
debit (requetes/s), latence (mediane, p95, p99, max) et erreurs, pour chaque niveau de concurrence.
Prerequis : l'API tourne (uvicorn fraudlens.api.main:app --port 8000) avec son modele et PostgreSQL.
Les transactions de test sont enregistrees dans la base (identifiants >= 900 000 000 000) : le simulateur avec
--reset vide la base.
Lancer : python -m fraudlens.streaming.load_test --requests 300 --concurrency 1,2,4,8
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports" / "load_test.csv"
ID_BASE = 900_000_000_000
TYPES = ["PAYMENT", "CASH_IN", "TRANSFER", "CASH_OUT", "DEBIT"]
TYPE_P = [0.35, 0.22, 0.20, 0.20, 0.03]


def make_payload(rng: np.random.Generator, tx_id: int) -> dict:
    """Une transaction plausible, avec des comptes tires dans un grand ensemble (peu de collisions entre clients)."""
    kind = str(rng.choice(TYPES, p=TYPE_P))
    amount = round(float(rng.lognormal(9.5, 1.3)), 2)
    old_o = round(float(amount + rng.lognormal(9.0, 1.5)), 2)
    old_d = round(float(rng.lognormal(10.0, 1.5)), 2) if kind in ("TRANSFER", "CASH_OUT") else 0.0
    return {
        "transaction_id": tx_id, "step": 900, "type": kind, "amount": amount,
        "source_account": f"LT{int(rng.integers(0, 10**7)):08d}",
        "destination_account": f"LD{int(rng.integers(0, 10**7)):08d}",
        "old_balance_orig": old_o, "new_balance_orig": round(max(old_o - amount, 0.0), 2),
        "old_balance_dest": old_d, "new_balance_dest": round(old_d + amount, 2) if old_d else 0.0,
    }


def summarize(latencies_ms: list[float], errors: int, wall_s: float, concurrency: int) -> dict:
    lat = np.asarray(latencies_ms, dtype="float64")
    ok = len(lat)
    return {
        "concurrence": concurrency, "requetes_ok": ok, "erreurs": errors,
        "debit_req_s": ok / wall_s if wall_s > 0 else float("nan"),
        "latence_moy_ms": float(lat.mean()) if ok else float("nan"),
        "latence_mediane_ms": float(np.percentile(lat, 50)) if ok else float("nan"),
        "latence_p95_ms": float(np.percentile(lat, 95)) if ok else float("nan"),
        "latence_p99_ms": float(np.percentile(lat, 99)) if ok else float("nan"),
        "latence_max_ms": float(lat.max()) if ok else float("nan"),
    }


def run_level(url: str, headers: dict, n_requests: int, concurrency: int, id_start: int, seed: int) -> tuple[dict, int]:
    local = threading.local()
    lock = threading.Lock()
    latencies: list[float] = []
    errors = [0]
    first_error: list[str] = []

    def client() -> httpx.Client:
        if not hasattr(local, "c"):
            local.c = httpx.Client(base_url=url, headers=headers, timeout=60.0)
        return local.c

    def one(i: int) -> None:
        rng = np.random.default_rng(seed + i)
        payload = {"transaction": make_payload(rng, id_start + i)}
        t0 = time.perf_counter()
        try:
            r = client().post("/predict", json=payload)
            ms = (time.perf_counter() - t0) * 1000
            if r.status_code == 200:
                with lock:
                    latencies.append(ms)
            else:
                with lock:
                    errors[0] += 1
                    if not first_error:
                        first_error.append(f"HTTP {r.status_code} : {r.text[:200]}")
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors[0] += 1
                if not first_error:
                    first_error.append(repr(exc)[:200])

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, range(n_requests)))
    wall = time.perf_counter() - start
    if first_error:
        print(f"   premiere erreur : {first_error[0]}")
    return summarize(latencies, errors[0], wall, concurrency), id_start + n_requests


def main() -> None:
    p = argparse.ArgumentParser(description="Test de charge de l'API FraudLens")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--requests", type=int, default=300, help="requetes par niveau de concurrence")
    p.add_argument("--concurrency", default="1,2,4,8", help="niveaux separes par des virgules")
    p.add_argument("--api-key", default=None)
    args = p.parse_args()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]

    try:
        h = httpx.get(f"{args.url}/health", headers=headers, timeout=10).json()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"API injoignable sur {args.url} ({exc!r}). Lance d'abord : uvicorn fraudlens.api.main:app --port 8000")
    if h.get("status") != "ok":
        sys.exit(f"API non prete : {h}")
    print(f"API : {args.url} | modele : {h.get('model')} | {args.requests} requetes par niveau")

    # ids uniques a chaque lancement (pas de collision entre deux executions)
    id_start = ID_BASE + int(time.time()) % 10_000_000 * 1000
    seed = int(time.time()) % 1_000_000
    run_level(args.url, headers, 20, 1, id_start, seed)          # echauffement (non compte)
    id_start += 20
    rows = []
    for c in levels:
        print(f"\nConcurrence {c} ...")
        row, id_start = run_level(args.url, headers, args.requests, c, id_start, seed + id_start)
        rows.append(row)
        print(f"   {row['requetes_ok']} ok | {row['erreurs']} erreurs | {row['debit_req_s']:.1f} req/s | "
              f"mediane {row['latence_mediane_ms']:.0f} ms | p95 {row['latence_p95_ms']:.0f} ms")

    df = pd.DataFrame(rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT, index=False, encoding="utf-8-sig")
    print("\n" + "=" * 78 + "\nRESULTATS DU TEST DE CHARGE\n" + "=" * 78)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"\nFichier : {REPORT}")


if __name__ == "__main__":
    main()
