"""Fonctions utilitaires pour evaluer et expliquer les scores d'anomalie."""
import numpy as np


def top_percent_metrics(y_true, scores, pct: float) -> dict:
    """Parmi les pct % de transactions les plus anormales : part des fraudes trouvees et precision."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n = len(y)
    k = max(1, int(np.ceil(n * pct / 100)))
    idx = np.argpartition(-s, k - 1)[:k]
    tp = int(y[idx].sum())
    total = int(y.sum())
    return {"k": k, "recall": tp / total if total else 0.0, "precision": tp / k}


def ecdf_normalize(scores, ref_quantiles) -> np.ndarray:
    """Convertit des scores bruts en rang percentile [0, 1] par rapport a une distribution de reference."""
    ref = np.asarray(ref_quantiles, dtype=float)
    return np.searchsorted(ref, np.asarray(scores, dtype=float), side="right") / len(ref)


def top_features_by_error(Z, Z_hat, names: list[str], k: int = 3) -> list[list[tuple[str, float]]]:
    """Pour chaque ligne : les k variables dont l'erreur de reconstruction est la plus forte."""
    errors = (np.asarray(Z, dtype=float) - np.asarray(Z_hat, dtype=float)) ** 2
    order = np.argsort(-errors, axis=1)[:, :k]
    return [[(names[j], float(errors[i, j])) for j in order[i]] for i in range(len(errors))]
