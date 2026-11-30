"""Valeurs SHAP : contribution de chaque variable a la prediction d'une transaction.

Pour LightGBM et XGBoost, les valeurs SHAP sont calculees par l'algorithme TreeSHAP integre aux
bibliotheques (resultat identique a shap.TreeExplainer, sans installation supplementaire).
Pour les autres modeles (arbre, Random Forest, regression logistique), la bibliotheque shap est utilisee.

Unite : log-odds pour LightGBM et XGBoost (une valeur positive augmente le risque de fraude).
"""
import numpy as np


def positive_class_values(values) -> np.ndarray:
    """Ramene la sortie de shap a un tableau 2D (n_lignes, n_variables) pour la classe fraude."""
    if isinstance(values, list):  # anciennes versions : une matrice par classe
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:  # nouvelles versions : (n_lignes, n_variables, n_classes)
        values = values[:, :, -1]
    return values


def top_contributions(shap_row, x_row, names: list[str], k: int = 5) -> list[dict]:
    """Les k variables qui contribuent le plus (en valeur absolue) a la prediction d'une transaction."""
    shap_row = np.asarray(shap_row, dtype=float)
    order = np.argsort(-np.abs(shap_row))[:k]
    return [
        {
            "feature": names[j],
            "value": float(x_row[j]),
            "shap": float(shap_row[j]),
            "effect": (
                "augmente le risque" if shap_row[j] > 1e-9 else "diminue le risque" if shap_row[j] < -1e-9 else "sans effet"
            ),
        }
        for j in order
    ]


def compute_shap_values(model, X: np.ndarray, background: np.ndarray | None = None):
    """Renvoie (valeurs SHAP 2D, unite, methode)."""
    name = type(model).__name__

    if name == "LGBMClassifier":
        contrib = np.asarray(model.predict(X, pred_contrib=True))
        return positive_class_values(contrib[:, :-1]), "log-odds", "TreeSHAP natif (LightGBM)"

    if name == "XGBClassifier":
        import xgboost as xgb

        kwargs = {}
        best = getattr(model, "best_iteration", None)
        if best is not None:
            kwargs["iteration_range"] = (0, int(best) + 1)
        contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True, **kwargs)
        return positive_class_values(np.asarray(contrib)[:, :-1]), "log-odds", "TreeSHAP natif (XGBoost)"

    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            f"Le modele retenu est de type {name} : installe la bibliotheque shap (pip install shap)."
        ) from exc

    if hasattr(model, "steps"):  # regression logistique : pipeline (log signe, standardisation, modele)
        prep, clf = model[:-1], model[-1]
        ref = background if background is not None else X
        ref = ref[np.linspace(0, len(ref) - 1, min(100, len(ref))).astype(int)]  # 100 lignes reparties sur tout le jeu
        bg = prep.transform(ref)
        values = shap.LinearExplainer(clf, bg).shap_values(prep.transform(X))
        return positive_class_values(values), "log-odds (variables transformees)", "shap.LinearExplainer"

    values = shap.TreeExplainer(model).shap_values(X)
    return positive_class_values(values), "probabilite", "shap.TreeExplainer"
