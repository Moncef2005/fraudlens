
import numpy as np

from fraudlens.api.schemas import TransactionIn
from fraudlens.streaming.load_test import ID_BASE, make_payload, summarize


def test_payloads_are_valid_and_unique():
    rng = np.random.default_rng(0)
    ids = set()
    for i in range(300):
        p = make_payload(rng, ID_BASE + i)
        TransactionIn(**p)            # doit passer la validation de l'API
        ids.add(p["transaction_id"])
    assert len(ids) == 300


def test_summarize():
    s = summarize([10.0, 20.0, 30.0, 40.0, 100.0], errors=1, wall_s=0.5, concurrency=4)
    assert s["requetes_ok"] == 5 and s["erreurs"] == 1
    assert s["debit_req_s"] == 10.0
    assert s["latence_mediane_ms"] == 30.0 and s["latence_max_ms"] == 100.0
    assert np.isnan(summarize([], 3, 1.0, 1)["latence_mediane_ms"])
