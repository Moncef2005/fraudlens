"""Detection d'anomalies non supervisee : Isolation Forest, Local Outlier Factor, Autoencoder.

Donnees : transactions TRANSFER et CASH_OUT (les seules ou la fraude existe), variables de l'etape 4.

Protocole :
  - Isolation Forest et LOF : appris SANS etiquettes (non supervise) sur un echantillon du train ;
  - Autoencoder : appris a reconstruire des transactions NORMALES du train (semi-supervise : les
    etiquettes servent seulement a ne garder que les transactions normales) ;
  - les etiquettes (isFraud) servent uniquement a EVALUER les scores sur validation et test ;
  - le seuil est choisi sur la validation, la mesure finale est faite sur le test.

Un score d'anomalie ELEVE = transaction INHABITUELLE. Ce n'est pas une preuve de fraude.

Usage :
    python -m fraudlens.anomaly.detect
"""
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from fraudlens.anomaly.utils import ecdf_normalize, top_features_by_error, top_percent_metrics  # noqa: E402
from fraudlens.core.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR, ROOT_DIR  # noqa: E402
from fraudlens.features.build import FEATURE_COLUMNS  # noqa: E402
from fraudlens.models.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from fraudlens.models.train import load_risk  # noqa: E402
from fraudlens.models.transforms import signed_log_money  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

MODELS_DIR = ROOT_DIR / "models_store"
DETECTORS = ["Isolation Forest", "Local Outlier Factor", "Autoencoder"]
CLIP = 10.0  # les variables standardisees sont limitees a +/- 10 ecarts-types (stabilite)


# ------------------------------------------------------------------ pretraitement
def fit_scaler(X: np.ndarray) -> StandardScaler:
    return StandardScaler().fit(signed_log_money(X))


def to_z(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    """Log signe sur les variables monetaires, standardisation, limitation a +/- CLIP."""
    return np.clip(scaler.transform(signed_log_money(X)), -CLIP, CLIP).astype(np.float32)


# ------------------------------------------------------------------ detecteurs
def fit_detectors(Z_unlabeled, Z_normal, seed: int = RANDOM_STATE, lof_size: int = 50_000, ae_max_iter: int = 25):
    """Entraine les 3 detecteurs. Renvoie (modeles, temps d'entrainement en secondes)."""
    rng = np.random.default_rng(seed)
    models, times = {}, {}

    t0 = time.perf_counter()
    models["Isolation Forest"] = IsolationForest(
        n_estimators=200, max_samples=256, random_state=seed, n_jobs=-1
    ).fit(Z_unlabeled)
    times["Isolation Forest"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    idx = rng.choice(len(Z_unlabeled), size=min(lof_size, len(Z_unlabeled)), replace=False)
    models["Local Outlier Factor"] = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=-1).fit(Z_unlabeled[idx])
    times["Local Outlier Factor"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    models["Autoencoder"] = MLPRegressor(
        hidden_layer_sizes=(32, 12, 32),
        activation="relu",
        batch_size=max(1, min(2048, int(0.8 * len(Z_normal)))),  # 10 % des donnees servent a l'arret anticipe
        max_iter=ae_max_iter,
        early_stopping=True,
        n_iter_no_change=3,
        random_state=seed,
    ).fit(Z_normal, Z_normal)
    times["Autoencoder"] = time.perf_counter() - t0
    return models, times


def score_all(models: dict, Z: np.ndarray) -> dict:
    """Scores d'anomalie (plus eleve = plus inhabituel) pour chaque detecteur."""
    scores = {
        "Isolation Forest": -models["Isolation Forest"].score_samples(Z),
        "Local Outlier Factor": -models["Local Outlier Factor"].score_samples(Z),
        "Autoencoder": ((Z - models["Autoencoder"].predict(Z)) ** 2).mean(axis=1),
    }
    return {k: np.nan_to_num(np.asarray(v, dtype=float), nan=0.0, posinf=1e12, neginf=-1e12) for k, v in scores.items()}


# ------------------------------------------------------------------ figures
def plot_pr_curves(y_test, scores_by_model: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, s in scores_by_model.items():
        precision, recall, _ = precision_recall_curve(y_test, s)
        ax.plot(recall, precision, label=name, lw=1.6)
    ax.axhline(float(np.mean(y_test)), color="grey", ls="--", lw=1, label="Hasard (prevalence)")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Precision")
    ax.set_title("Detection d'anomalies : courbes precision-rappel (TEST)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "11_anomaly_pr_curves.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Figure : {path.name}")


def plot_score_distribution(y_test, norm_scores: np.ndarray, name: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = np.linspace(0, 1, 41)
    ax.hist(norm_scores[y_test == 0], bins=bins, alpha=0.6, color="#4C78A8", label="Normales")
    ax.hist(norm_scores[y_test == 1], bins=bins, alpha=0.7, color="#E45756", label="Fraudes")
    ax.set_yscale("log")
    ax.set_xlabel("Score d'anomalie normalise (rang percentile, 0 a 1)")
    ax.set_ylabel("Effectif (echelle log)")
    ax.set_title(f"Distribution du score d'anomalie - {name} (TEST)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = FIGURES_DIR / "12_anomaly_score_distribution.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Figure : {path.name}")


# ------------------------------------------------------------------ programme principal
def main() -> None:
    Xtr, ytr = load_risk("train")
    Xva, yva = load_risk("val")
    Xte, yte = load_risk("test")
    print("Donnees (TRANSFER et CASH_OUT) :")
    for name, y in (("train", ytr), ("val", yva), ("test", yte)):
        print(f"  {name:<6} {len(y):>10,} lignes | fraudes : {int(y.sum()):>6,} | taux : {y.mean():.4%}")

    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(Xtr), size=min(500_000, len(Xtr)), replace=False)
    X_sample, y_sample = Xtr[sample_idx], ytr[sample_idx]

    scaler = fit_scaler(X_sample)
    Z_unlabeled = to_z(scaler, X_sample)
    Z_normal = Z_unlabeled[y_sample == 0]
    Zva, Zte = to_z(scaler, Xva), to_z(scaler, Xte)
    print(f"\nEchantillon d'apprentissage : {len(Z_unlabeled):,} lignes (non supervise) | normales : {len(Z_normal):,} (autoencodeur)")

    print("\nEntrainement des detecteurs...")
    models, fit_times = fit_detectors(Z_unlabeled, Z_normal)

    t0 = time.perf_counter()
    val_scores = score_all(models, Zva)
    score_time = time.perf_counter() - t0
    test_scores = score_all(models, Zte)

    rows = []
    for name in DETECTORS:
        s_val, s_test = val_scores[name], test_scores[name]
        thr = best_f1_threshold(yva, s_val)
        mv = compute_metrics(yva, s_val, thr)
        mt = compute_metrics(yte, s_test, thr)
        t1 = top_percent_metrics(yte, s_test, 1)
        t5 = top_percent_metrics(yte, s_test, 5)
        stability = float(ks_2samp(s_val[yva == 0], s_test[yte == 0]).statistic)
        rows.append(
            {
                "Detecteur": name,
                "ROC-AUC val": mv["roc_auc"],
                "PR-AUC val": mv["pr_auc"],
                "ROC-AUC test": mt["roc_auc"],
                "PR-AUC test": mt["pr_auc"],
                "Gain PR-AUC vs hasard (test)": mt["pr_auc_lift"],
                "Fraudes dans le top 1% (test)": t1["recall"],
                "Precision top 1% (test)": t1["precision"],
                "Fraudes dans le top 5% (test)": t5["recall"],
                "Precision (seuil val)": mt["precision"],
                "Rappel (seuil val)": mt["recall"],
                "FP": mt["fp"],
                "FN": mt["fn"],
                "Instabilite KS (normales val vs test)": stability,
                "Entrainement (s)": fit_times[name],
            }
        )

    results = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "anomaly_comparison.csv"
    results.round(6).to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print("DETECTION D'ANOMALIES (non supervisee) : qualite du classement des transactions")
    print("=" * 100)
    print(results[["Detecteur", "ROC-AUC val", "PR-AUC val", "ROC-AUC test", "PR-AUC test", "Gain PR-AUC vs hasard (test)"]]
          .round(4).to_string(index=False))
    print("\nTaux de detection (test) : part des fraudes parmi les transactions les plus anormales")
    print(results[["Detecteur", "Fraudes dans le top 1% (test)", "Precision top 1% (test)", "Fraudes dans le top 5% (test)"]]
          .round(4).to_string(index=False))
    print("\nAvec le seuil choisi sur la validation (meilleur F1) :")
    print(results[["Detecteur", "Precision (seuil val)", "Rappel (seuil val)", "FP", "FN", "Instabilite KS (normales val vs test)",
                   "Entrainement (s)"]].round(4).to_string(index=False))
    print(f"\nTemps de scoring de la validation ({len(Zva):,} lignes, 3 detecteurs) : {score_time:.1f} s")
    print("Hasard : precision = prevalence ; un detecteur utile doit la depasser nettement.")

    # Rang percentile de reference (validation) : prepare le score d'anomalie 0-1 du futur moteur de scoring
    ref = {n: np.quantile(val_scores[n], np.linspace(0, 1, 1001)) for n in DETECTORS}
    best = results.loc[results["PR-AUC val"].idxmax(), "Detecteur"]
    print(f"\nMeilleur detecteur sur la VALIDATION (PR-AUC) : {best}")

    # Explication : variables les plus inhabituelles de la transaction la plus anormale (autoencodeur)
    top = int(np.argmax(test_scores["Autoencoder"]))
    hat = models["Autoencoder"].predict(Zte[top : top + 1])
    expl = top_features_by_error(Zte[top : top + 1], hat, FEATURE_COLUMNS, k=3)[0]
    label = "fraude" if yte[top] == 1 else "normale"
    print(f"\nExemple : transaction la plus anormale du test (etiquette reelle : {label}). Variables les plus inhabituelles :")
    for fname, err in expl:
        print(f"   - {fname} (erreur de reconstruction {err:.1f})")

    plot_pr_curves(yte, test_scores)
    plot_score_distribution(yte, ecdf_normalize(test_scores[best], ref[best]), best)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "features": FEATURE_COLUMNS,
            "scaler": scaler,
            "clip": CLIP,
            "models": models,
            "reference_quantiles": ref,
            "scope": "TRANSFER et CASH_OUT",
        },
        MODELS_DIR / "anomaly_models.joblib",
    )
    print(f"\nTableau : {csv_path}")
    print(f"Modeles sauvegardes : {MODELS_DIR / 'anomaly_models.joblib'}")


if __name__ == "__main__":
    main()
