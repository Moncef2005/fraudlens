"""Logique du tableau de bord (fonctions pures, testables sans Streamlit)."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

LEVELS = ["Faible", "Modéré", "Élevé"]


def risk_only(df: pd.DataFrame) -> pd.DataFrame:
    """Transactions des types TRANSFER et CASH_OUT (les seules ou la fraude existe)."""
    return df[(df["type_TRANSFER"] == 1) | (df["type_CASH_OUT"] == 1)]


def moderate_threshold(y_true, scores, thr_high: float, recall_target: float = 0.95) -> float:
    """Seuil 'modere' : le plus eleve des seuils pour lesquels le rappel atteint recall_target.

    Il ne depasse jamais le seuil 'eleve'.
    """
    if int(np.sum(y_true)) == 0:  # aucune fraude : pas de courbe precision-rappel possible
        return float(thr_high)
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    ok = recall[:-1] >= recall_target
    if not ok.any():
        return float(thr_high)
    return float(min(thresholds[ok].max(), thr_high))


def assign_risk_level(scores, thr_high: float, thr_moderate: float) -> np.ndarray:
    """Faible / Modere / Eleve selon deux seuils sur le score du modele supervise."""
    s = np.asarray(scores, dtype=float)
    return np.where(s >= thr_high, "Élevé", np.where(s >= thr_moderate, "Modéré", "Faible"))


def performance_by_window(df: pd.DataFrame, thr: float, window: int = 24) -> pd.DataFrame:
    """Precision et rappel par fenetre de temps (par defaut 24 steps = 1 jour), au seuil donne."""
    if df.empty:
        return pd.DataFrame(columns=["fenetre", "debut_step", "transactions", "fraudes", "signalees", "precision", "rappel"])
    start = int(df["step"].min())
    win = (df["step"].to_numpy() - start) // window
    flagged = df["score_supervised"].to_numpy() >= thr
    fraud = df["isFraud"].to_numpy() == 1
    rows = []
    for w in np.unique(win):
        m = win == w
        n_flag, n_fraud = int(flagged[m].sum()), int(fraud[m].sum())
        tp = int((flagged[m] & fraud[m]).sum())
        lo = start + int(w) * window
        rows.append(
            {
                "fenetre": f"steps {lo}-{lo + window - 1}",
                "debut_step": lo,
                "transactions": int(m.sum()),
                "fraudes": n_fraud,
                "signalees": n_flag,
                "precision": tp / n_flag if n_flag else np.nan,
                "rappel": tp / n_fraud if n_fraud else np.nan,
            }
        )
    return pd.DataFrame(rows)
