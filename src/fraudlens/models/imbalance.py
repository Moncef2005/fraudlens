"""Comparaison des methodes de gestion du desequilibre des classes.

Meme modele (LightGBM, ou XGBoost a defaut), memes donnees, memes metriques : seule la strategie change.

Strategies comparees :
  1. aucune methode (sans poids)
  2. poids de classes
  3. sous-echantillonnage aleatoire de la classe normale
  4. sur-echantillonnage aleatoire de la classe fraude
  5. SMOTE (fraudes synthetiques)

Regles anti-fuite :
  - le re-echantillonnage est applique au TRAIN uniquement (jamais a la validation ni au test) ;
  - le seuil est choisi sur la validation (distribution reelle), la mesure finale est faite sur le test.

Usage :
    python -m fraudlens.models.imbalance
"""
import inspect
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraudlens.core.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR  # noqa: E402
from fraudlens.models.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from fraudlens.models.train import load_risk  # noqa: E402

RATIO = 0.1  # apres re-echantillonnage : fraudes / normales = 0.1 (soit 1 fraude pour 10 normales)
N_SEEDS = 1  # mettre 3 pour mesurer la variabilite (3 fois plus long)

# libelle : type de strategie
STRATEGIES = {
    "Aucune (sans poids)": "none",
    "Poids de classes": "weights",
    "Sous-echantillonnage aleatoire": "under",
    "Sur-echantillonnage aleatoire": "over",
    "SMOTE": "smote",
}


def resample(kind: str, X: np.ndarray, y: np.ndarray, seed: int):
    """Re-echantillonne le TRAIN selon la strategie (les poids ne modifient pas les donnees)."""
    if kind in ("none", "weights"):
        return X, y
    if kind == "under":
        from imblearn.under_sampling import RandomUnderSampler

        sampler = RandomUnderSampler(sampling_strategy=RATIO, random_state=seed)
    elif kind == "over":
        from imblearn.over_sampling import RandomOverSampler

        sampler = RandomOverSampler(sampling_strategy=RATIO, random_state=seed)
    elif kind == "smote":
        from imblearn.over_sampling import SMOTE

        sampler = SMOTE(sampling_strategy=RATIO, k_neighbors=5, random_state=seed)
    else:
        raise ValueError(f"Strategie inconnue : {kind}")
    Xr, yr = sampler.fit_resample(X, y)
    return Xr.astype(np.float32, copy=False), yr.astype(np.int8, copy=False)


def make_booster(scale_pos_weight: float, seed: int):
    """Renvoie (nom, modele, fonction d'entrainement) : LightGBM, ou XGBoost a defaut."""
    try:
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            n_estimators=800,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )

        def fit(Xtr, ytr, Xva, yva):
            kwargs = {"eval_metric": "average_precision", "callbacks": [lgb.early_stopping(50, verbose=False)]}
            if "eval_X" in inspect.signature(model.fit).parameters:  # versions recentes de LightGBM
                model.fit(Xtr, ytr, eval_X=Xva, eval_y=yva, **kwargs)
            else:
                model.fit(Xtr, ytr, eval_set=[(Xva, yva)], **kwargs)

        return "LightGBM", model, fit
    except ImportError:
        pass

    try:
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=500,
            learning_rate=0.08,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=40,
            n_jobs=-1,
            random_state=seed,
        )

        def fit(Xtr, ytr, Xva, yva):
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

        return "XGBoost", model, fit
    except ImportError:
        raise RuntimeError("Installe lightgbm ou xgboost : pip install lightgbm xgboost") from None


def plot_comparison(summary: pd.DataFrame) -> None:
    metrics = ["PR-AUC test", "Precision test", "Rappel test"]
    colors = ["#1F3A5F", "#3B7DD8", "#E45756"]
    x = np.arange(len(summary))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (m, c) in enumerate(zip(metrics, colors)):
        ax.bar(x + (i - 1) * width, summary[m], width, label=m, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace(" ", "\n", 1) for s in summary.index], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Methodes de gestion du desequilibre (jeu de test, seuil choisi sur la validation)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "10_imbalance_comparison.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Figure : {path.name}")


def main() -> None:
    Xtr, ytr = load_risk("train")
    Xva, yva = load_risk("val")
    Xte, yte = load_risk("test")

    n_pos = int(ytr.sum())
    scale_pos_weight = (len(ytr) - n_pos) / max(n_pos, 1)
    print(f"Train : {len(ytr):,} lignes | fraudes : {n_pos:,} | poids de classe : {scale_pos_weight:.0f}")
    print(f"Ratio cible apres re-echantillonnage : {RATIO} (1 fraude pour {1 / RATIO:.0f} normales) | graines : {N_SEEDS}")

    rows = []
    model_name = ""
    for label, kind in STRATEGIES.items():
        for k in range(N_SEEDS):
            seed = RANDOM_STATE + k
            print(f"\n>>> {label} (graine {seed})")
            t0 = time.perf_counter()
            Xr, yr = resample(kind, Xtr, ytr, seed)
            resample_time = time.perf_counter() - t0
            print(f"    donnees d'entrainement : {len(yr):,} lignes, dont {int(yr.sum()):,} fraudes ({yr.mean():.2%})")

            spw = scale_pos_weight if kind == "weights" else 1.0
            model_name, model, fit_fn = make_booster(spw, seed)
            t0 = time.perf_counter()
            fit_fn(Xr, yr, Xva, yva)
            fit_time = time.perf_counter() - t0

            s_val = model.predict_proba(Xva)[:, 1]
            s_test = model.predict_proba(Xte)[:, 1]
            thr = best_f1_threshold(yva, s_val)  # seuil choisi sur la VALIDATION (distribution reelle)
            mv = compute_metrics(yva, s_val, thr)
            mt = compute_metrics(yte, s_test, thr)

            rows.append(
                {
                    "Strategie": label,
                    "Lignes train": len(yr),
                    "Fraudes train": int(yr.sum()),
                    "PR-AUC val": mv["pr_auc"],
                    "Seuil": thr,
                    "PR-AUC test": mt["pr_auc"],
                    "ROC-AUC test": mt["roc_auc"],
                    "Precision test": mt["precision"],
                    "Rappel test": mt["recall"],
                    "F1 test": mt["f1"],
                    "FPR test": mt["fpr"],
                    "FP": mt["fp"],
                    "FN": mt["fn"],
                    "Entrainement (s)": fit_time + resample_time,
                }
            )
            print(
                f"    val : PR-AUC {mv['pr_auc']:.4f} || test : PR-AUC {mt['pr_auc']:.4f}, "
                f"precision {mt['precision']:.4f}, rappel {mt['recall']:.4f}, F1 {mt['f1']:.4f}"
            )
            del Xr, yr, model

    raw = pd.DataFrame(rows)
    summary = raw.groupby("Strategie", sort=False).mean(numeric_only=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "imbalance_comparison.csv"
    summary.round(6).to_csv(csv_path, encoding="utf-8-sig")

    show_cols = ["Lignes train", "PR-AUC val", "PR-AUC test", "Precision test", "Rappel test", "F1 test", "FP", "FN"]
    print("\n" + "=" * 100)
    print(f"COMPARAISON DES STRATEGIES ({model_name}, seuil choisi sur la validation, mesure sur le test)")
    print("=" * 100)
    print(summary[show_cols].round(4).to_string())
    if N_SEEDS > 1:
        std = raw.groupby("Strategie", sort=False)[["PR-AUC test", "F1 test"]].std()
        print("\nEcart-type entre graines :")
        print(std.round(4).to_string())
    print("\nTemps (s) :", summary["Entrainement (s)"].round(0).to_dict())

    best = summary["PR-AUC val"].idxmax()
    print(f"\nMeilleure strategie sur la VALIDATION (PR-AUC) : {best}")
    print("Attention : si les ecarts sont faibles (quelques milliemes), ils peuvent etre du bruit.")

    plot_comparison(summary)
    print(f"Tableau : {csv_path}")


if __name__ == "__main__":
    main()
