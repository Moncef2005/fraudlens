import numpy as np
import pandas as pd
import pytest

from fraudlens.features.build import FEATURE_COLUMNS, ID_COLUMNS, TYPES, build_features


def make_df() -> pd.DataFrame:
    rows = [
        # tx_id, step, type, amount, nameOrig, oldO, newO, nameDest, oldD, newD, isFraud
        (0, 1, "TRANSFER", 400.0, "A1", 1000.0, 600.0, "D1", 0.0, 400.0, 0),
        (1, 1, "CASH_OUT", 100.0, "A2", 500.0, 400.0, "D2", 50.0, 150.0, 0),
        (2, 2, "TRANSFER", 700.0, "A1", 700.0, 0.0, "D1", 400.0, 400.0, 1),
        (3, 3, "PAYMENT", 20.0, "A3", 80.0, 60.0, "M1", 0.0, 0.0, 0),
        (4, 3, "CASH_IN", 300.0, "A4", 100.0, 400.0, "D3", 900.0, 600.0, 0),
        (5, 5, "CASH_OUT", 250.0, "A5", 250.0, 0.0, "D1", 400.0, 400.0, 1),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "tx_id", "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud",
        ],
    )


def test_columns_and_no_label_in_features():
    out = build_features(make_df())
    assert list(out.columns) == ID_COLUMNS + FEATURE_COLUMNS
    assert not ({"isFraud", "isFlaggedFraud", "tx_id", "step"} & set(FEATURE_COLUMNS))
    assert not out[FEATURE_COLUMNS].isna().any().any()


def test_type_one_hot_is_exclusive():
    out = build_features(make_df())
    onehot = out[[f"type_{t}" for t in TYPES]]
    assert (onehot.sum(axis=1) == 1).all()


def test_balance_errors_and_flags():
    out = build_features(make_df())
    assert out.loc[0, "err_orig"] == 0
    assert out.loc[0, "err_dest"] == 0
    assert out.loc[2, "err_dest"] == 700  # destinataire inchange alors que 700 sont envoyes
    assert out.loc[2, "orig_emptied"] == 1
    assert out.loc[2, "amount_equals_orig_balance"] == 1
    assert out.loc[2, "dest_unchanged"] == 1
    assert out.loc[0, "orig_emptied"] == 0
    assert out.loc[0, "dest_zero_before"] == 1


def test_history_counts_only_past():
    out = build_features(make_df())
    assert out["dest_prev_count"].tolist() == [0, 0, 1, 0, 0, 2]
    assert out["orig_prev_count"].tolist() == [0, 0, 1, 0, 0, 0]
    assert out["dest_steps_since_last"].tolist() == [-1, -1, 1, -1, -1, 3]


def test_no_future_information_used():
    """Les variables d'une transaction ne changent pas si on supprime les transactions suivantes."""
    df = make_df()
    full = build_features(df)
    truncated = build_features(df.iloc[:4])
    pd.testing.assert_frame_equal(full.iloc[:4].reset_index(drop=True), truncated.reset_index(drop=True))


def test_unsorted_input_is_rejected():
    df = make_df().iloc[::-1]
    with pytest.raises(ValueError):
        build_features(df)
