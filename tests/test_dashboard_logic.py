import numpy as np
import pandas as pd
import pytest

from fraudlens.dashboard.logic import assign_risk_level, moderate_threshold, performance_by_window, risk_only


def test_assign_risk_level():
    levels = assign_risk_level([0.0, 0.2, 0.5, 0.9], thr_high=0.8, thr_moderate=0.3)
    assert levels.tolist() == ["Faible", "Faible", "Modéré", "Élevé"]


def test_moderate_threshold_reaches_recall_and_never_exceeds_high():
    y = np.array([0] * 90 + [1] * 10)
    scores = np.concatenate([np.linspace(0, 0.5, 90), np.linspace(0.4, 0.99, 10)])
    thr = moderate_threshold(y, scores, thr_high=0.8, recall_target=0.95)
    assert thr <= 0.8
    recall = ((scores >= thr) & (y == 1)).sum() / 10
    assert recall >= 0.95


def test_moderate_threshold_falls_back_to_high_when_unreachable():
    y = np.array([0, 0, 0, 0])  # aucune fraude
    assert moderate_threshold(y, [0.1, 0.2, 0.3, 0.4], thr_high=0.7) == pytest.approx(0.7)


def test_risk_only_keeps_transfer_and_cash_out():
    df = pd.DataFrame({"type_TRANSFER": [1, 0, 0], "type_CASH_OUT": [0, 1, 0]})
    assert len(risk_only(df)) == 2


def test_performance_by_window():
    df = pd.DataFrame(
        {
            "step": [0, 1, 2, 24, 25, 26],
            "isFraud": [1, 0, 1, 1, 0, 0],
            "score_supervised": [0.9, 0.1, 0.2, 0.9, 0.9, 0.1],
        }
    )
    perf = performance_by_window(df, thr=0.5, window=24)
    assert perf["transactions"].tolist() == [3, 3]
    assert perf["fraudes"].tolist() == [2, 1]
    assert perf["signalees"].tolist() == [1, 2]
    assert perf["rappel"].tolist() == pytest.approx([0.5, 1.0])
    assert perf["precision"].tolist() == pytest.approx([1.0, 0.5])
    assert performance_by_window(df.iloc[0:0], 0.5).empty
