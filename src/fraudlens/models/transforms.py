"""Transformations reutilisables (module importable : necessaire pour sauvegarder les modeles avec joblib)."""
import numpy as np

from fraudlens.features.build import FEATURE_COLUMNS

# Colonnes monetaires tres asymetriques (et parfois negatives pour err_orig / err_dest)
MONEY_COLUMNS = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "err_orig",
    "err_dest",
]
MONEY_IDX = [FEATURE_COLUMNS.index(c) for c in MONEY_COLUMNS]


def signed_log_money(X):
    """Log signe sign(x) * log(1 + |x|) sur les colonnes monetaires : reduit l'asymetrie (linearisation)."""
    X = np.array(X, dtype=np.float32, copy=True)
    for j in MONEY_IDX:
        X[:, j] = np.sign(X[:, j]) * np.log1p(np.abs(X[:, j]))
    return X
