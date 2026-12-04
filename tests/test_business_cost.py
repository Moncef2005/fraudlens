import numpy as np
import pandas as pd

from fraudlens.evaluation.business_cost import HIGH_LEVEL, cost_at, evaluate


def sample():
    return pd.DataFrame({
        "risk_score": [95.0, 80.0, 60.0, 10.0, 5.0, 2.0],
        "amount": [1000.0, 500.0, 200.0, 300.0, 100.0, 50.0],
        "isFraud": [1, 0, 1, 1, 0, 0],
        "risk_level": [HIGH_LEVEL, HIGH_LEVEL, "Mod\u00e9r\u00e9", "Faible", "Faible", "Faible"],
    })


def test_cost_at_counts_and_amounts():
    df = sample()
    r = cost_at(df["risk_score"].to_numpy(), df["amount"].to_numpy(), df["isFraud"].to_numpy() == 1, 50.0, 5.0)
    assert r["alerts"] == 3 and r["frauds_caught"] == 2 and r["frauds_missed"] == 1 and r["false_alerts"] == 1
    assert r["amount_saved"] == 1200.0 and r["amount_missed"] == 300.0
    assert r["net_gain"] == 1500.0 - (300.0 + 5.0 * 3)


def test_evaluate_finds_best_threshold_and_current():
    out = evaluate(sample(), review_cost=5.0, step=1.0)
    s = out["summary"]
    assert s["total_fraud_amount"] == 1500.0
    assert s["optimal"]["net_gain"] >= s["current_high_level"]["net_gain"]
    assert s["optimal"]["threshold"] <= 10.0  # attraper aussi la fraude a 300 coute 5 seulement
    assert s["current_high_level"]["threshold"] == 80.0
    assert len(out["curve"]) == 101


def test_high_review_cost_raises_threshold():
    cheap = evaluate(sample(), review_cost=1.0, step=1.0)["summary"]["optimal"]["threshold"]
    dear = evaluate(sample(), review_cost=1000.0, step=1.0)["summary"]["optimal"]["threshold"]
    assert dear >= cheap
