"""Entrainement et comparaison des modeles supervises de detection de fraude.

Donnees : variables de features_train / features_val / features_test, restreintes aux types
TRANSFER et CASH_OUT (les seuls types ou la fraude existe dans PaySim).

Protocole :
  - entrainement sur le TRAIN ;
  - validation : arret anticipe des boostings et choix du seuil de decision (F1 maximal) ;
  - TEST : utilise une seule fois, pour la mesure finale (jamais pour choisir quoi que ce soit).

Desequilibre des classes : poids de classes + reglage du seuil.

Usage :
    python -m fraudlens.models.train
"""
import inspect
import json
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from fraudlens.core.config import FIGURES_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, ROOT_DIR  # noqa: E402
from fraudlens.features.build import FEATURE_COLUMNS  # noqa: E402
from fraudlens.models.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from fraudlens.models.transforms import signed_log_money  # noqa: E402

MODELS_DIR = ROOT_DIR / "models_store"
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_risk(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Charge features_<name>.parquet et garde les transactions TRANSFER et CASH_OUT."""
    path = PROCESSED_DIR / f"features_{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lance d'abord : python -m fraudlens.features.build")
    df = pd.read_parquet(path, columns=["isFraud"] + FEATURE_COLUMNS)
    df = df[(df["type_TRANSFER"] == 1) | (df["type_CASH_OUT"] == 1)]
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["isFraud"].to_numpy(dtype=np.int8)
    return X, y


def build_models(scale_pos_weight: float) -> dict:
    """Renvoie {nom: (modele, fonction d'entrainement)}."""

    def plain_fit(model, Xtr, ytr, Xva, yva):
        model.fit(Xtr, ytr)

    models = {
        "Logistic Regression": (
            Pipeline(
                [
                    ("log", FunctionTransformer(signed_log_money, validate=False)),
                    ("scale", StandardScaler()),
                    ("clf", LogisticRegression(class_weight="balanced", max_iter=300)),
                ]
            ),
            plain_fit,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=100, class_weight="balanced", random_state=RANDOM_STATE
            ),
            plain_fit,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=100,
                max_depth=14,
                min_samples_leaf=20,
                max_samples=0.3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            plain_fit,
        ),
    }

    try:
        from xgboost import XGBClassifier

        def fit_xgb(model, Xtr, ytr, Xva, yva):
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

        models["XGBoost"] = (
            XGBClassifier(
                n_estimators=500,
                learning_rate=0.08,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                tree_method="hist",
                eval_metric="aucpr",
                early_stopping_rounds=40,
                importance_type="gain",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            fit_xgb,
        )
    except ImportError:
        print("XGBoost non installe : modele ignore (pip install xgboost).")

    try:
        import lightgbm as lgb

        def fit_lgbm(model, Xtr, ytr, Xva, yva):
            kwargs = {"eval_metric": "average_precision", "callbacks": [lgb.early_stopping(50, verbose=False)]}
            if "eval_X" in inspect.signature(model.fit).parameters:  # versions recentes de LightGBM
                model.fit(Xtr, ytr, eval_X=Xva, eval_y=yva, **kwargs)
            else:
                model.fit(Xtr, ytr, eval_set=[(Xva, yva)], **kwargs)

        models["LightGBM"] = (
            lgb.LGBMClassifier(
                n_estimators=800,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                importance_type="gain",
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
            fit_lgbm,
        )
    except ImportError:
        print("LightGBM non installe : modele ignore (pip install lightgbm).")

    return models


def plot_pr_curves(y_test, scores_by_model: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, scores in scores_by_model.items():
        precision, recall, _ = precision_recall_curve(y_test, scores)
        ax.plot(recall, precision, label=name, lw=1.6)
    ax.axhline(float(np.mean(y_test)), color="grey", ls="--", lw=1, label="Hasard (prevalence)")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Precision")
    ax.set_title("Courbes precision-rappel sur le jeu de TEST (TRANSFER et CASH_OUT)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "08_pr_curves_test.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Figure : {path.name}")


def plot_importance(model, name: str) -> None:
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return
    order = np.argsort(importances)[::-1][:15][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.barh([FEATURE_COLUMNS[i] for i in order], np.asarray(importances)[order], color="#4C78A8")
    ax.set_title(f"Importance des variables - {name} (15 premieres)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    path = FIGURES_DIR / "09_feature_importance.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Figure : {path.name}")


def main() -> None:
    Xtr, ytr = load_risk("train")
    Xva, yva = load_risk("val")
    Xte, yte = load_risk("test")

    print("Donnees (TRANSFER et CASH_OUT uniquement) :")
    for name, y in (("train", ytr), ("val", yva), ("test", yte)):
        print(f"  {name:<6} {len(y):>10,} lignes | fraudes : {int(y.sum()):>6,} | taux : {y.mean():.4%}")

    n_pos = int(ytr.sum())
    scale_pos_weight = (len(ytr) - n_pos) / max(n_pos, 1)
    print(f"\nPoids de la classe fraude (scale_pos_weight) : {scale_pos_weight:.0f}")

    models = build_models(scale_pos_weight)
    rows = []
    fitted = {}
    test_scores = {}

    for name, (model, fit_fn) in models.items():
        print(f"\n>>> {name}")
        t0 = time.perf_counter()
        fit_fn(model, Xtr, ytr, Xva, yva)
        fit_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        s_val = model.predict_proba(Xva)[:, 1]
        latency_us = (time.perf_counter() - t0) / len(Xva) * 1e6
        s_test = model.predict_proba(Xte)[:, 1]

        thr = best_f1_threshold(yva, s_val)  # seuil choisi sur la VALIDATION
        mv = compute_metrics(yva, s_val, thr)
        mt = compute_metrics(yte, s_test, thr)

        fitted[name] = model
        test_scores[name] = s_test
        rows.append(
            {
                "Modele": name,
                "PR-AUC val": mv["pr_auc"],
                "ROC-AUC val": mv["roc_auc"],
                "Seuil": thr,
                "PR-AUC test": mt["pr_auc"],
                "ROC-AUC test": mt["roc_auc"],
                "Precision test": mt["precision"],
                "Rappel test": mt["recall"],
                "F1 test": mt["f1"],
                "FPR test": mt["fpr"],
                "FNR test": mt["fnr"],
                "TP": mt["tp"],
                "FP": mt["fp"],
                "FN": mt["fn"],
                "TN": mt["tn"],
                "Gain PR-AUC vs hasard (test)": mt["pr_auc_lift"],
                "Entrainement (s)": fit_time,
                "Latence (us/transaction)": latency_us,
            }
        )
        print(
            f"    val : PR-AUC {mv['pr_auc']:.4f} | seuil {thr:.4f} || "
            f"test : PR-AUC {mt['pr_auc']:.4f}, precision {mt['precision']:.4f}, rappel {mt['recall']:.4f}, "
            f"F1 {mt['f1']:.4f} | entrainement {fit_time:.0f} s"
        )

    results = pd.DataFrame(rows)

    # Selection du modele final sur la VALIDATION (jamais sur le test)
    best_row = results.loc[results["PR-AUC val"].idxmax()]
    best_name = best_row["Modele"]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "model_comparison.csv"
    results.round(6).to_csv(csv_path, index=False, encoding="utf-8-sig")

    show = results[
        ["Modele", "PR-AUC val", "PR-AUC test", "ROC-AUC test", "Precision test", "Rappel test", "F1 test", "FPR test"]
    ].round(4)
    print("\n" + "=" * 100)
    print("COMPARAISON DES MODELES (seuil choisi sur la validation, mesure finale sur le test)")
    print("=" * 100)
    print(show.to_string(index=False))
    print("\nErreurs sur le test (TP = fraudes trouvees, FN = fraudes manquees, FP = fausses alertes) :")
    print(results[["Modele", "TP", "FN", "FP", "TN", "Entrainement (s)", "Latence (us/transaction)"]].round(1).to_string(index=False))
    print(f"\nModele retenu (meilleure PR-AUC sur la validation) : {best_name}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "name": best_name,
            "model": fitted[best_name],
            "threshold": float(best_row["Seuil"]),
            "features": FEATURE_COLUMNS,
            "scope": "TRANSFER et CASH_OUT",
        },
        MODELS_DIR / "best_model.joblib",
    )
    selection = {
        "selected_model": best_name,
        "selection_criterion": "PR-AUC sur la validation",
        "threshold": float(best_row["Seuil"]),
        "test_metrics": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                         for k, v in best_row.items() if k != "Modele"},
    }
    (REPORTS_DIR / "model_selection.json").write_text(
        json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_pr_curves(yte, test_scores)
    tree_names = [n for n, m in fitted.items() if hasattr(m, "feature_importances_")]
    if tree_names:
        tree_rows = results[results["Modele"].isin(tree_names)]
        imp_name = tree_rows.loc[tree_rows["PR-AUC val"].idxmax(), "Modele"]
        plot_importance(fitted[imp_name], imp_name)
    print(f"\nTableau : {csv_path}")
    print(f"Modele sauvegarde : {MODELS_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
