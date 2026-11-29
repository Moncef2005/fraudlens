"""Metriques adaptees aux classes tres desequilibrees (l'accuracy n'est pas utilisee)."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y_true, scores) -> float:
    """Seuil de decision qui maximise le F1 (a calculer sur la VALIDATION, jamais sur le test)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]
    denom = p + r
    f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    if len(f1) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(f1))])


def compute_metrics(y_true, scores, threshold: float) -> dict:
    """Metriques de classification pour un seuil donne (prediction = score >= seuil)."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    y_pred = (scores >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    prevalence = float(y_true.mean())
    both_classes = 0 < y_true.sum() < len(y_true)
    pr_auc = float(average_precision_score(y_true, scores)) if both_classes else float("nan")
    roc_auc = float(roc_auc_score(y_true, scores)) if both_classes else float("nan")

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "prevalence": prevalence,
        "pr_auc_lift": pr_auc / prevalence if prevalence > 0 else float("nan"),
    }
