"""Mise au point du score de risque combine (0 a 100) : poids, calibration, seuils, evaluation.

Tout est regle sur la VALIDATION ; le TEST sert une seule fois a mesurer le resultat.
Prerequis : python -m fraudlens.dashboard.prepare_data (scores des modeles sur validation et test).

Etapes :
  1. composantes : supervise, anomalie, comportement (rangs percentiles entre 0 et 1) ;
  2. poids : on teste toutes les combinaisons (pas de 0,1) et on garde la meilleure PR-AUC de validation ;
     si le gain par rapport au modele supervise seul est trop faible (< MIN_GAIN), on garde le supervise seul ;
  3. calibration de Platt : le score combine devient une probabilite estimee, donc un score de 0 a 100 ;
  4. seuils : eleve = meilleur F1 en validation ; modere = rappel de validation >= 95 % ;
  5. verification : le moteur de scoring reproduit les valeurs calculees ici.

Usage :
    python -m fraudlens.scoring.fit_scoring
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fraudlens.anomaly.utils import ecdf_normalize  # noqa: E402
from fraudlens.core.config import FIGURES_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, ROOT_DIR  # noqa: E402
from fraudlens.dashboard.logic import moderate_threshold  # noqa: E402
from fraudlens.models.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from fraudlens.scoring.engine import (  # noqa: E402
    BEHAVIOR_FLAGS,
    CONFIG_PATH,
    LEVELS,
    RiskScorer,
    assign_level,
    behavior_score,
    combine,
    platt,
    risk_mask,
    to_logit,
)

DATA_PATH = PROCESSED_DIR / "dashboard_scored.parquet"
ANOMALY_COLUMNS = ["anom_iforest", "anom_lof", "anom_ae"]
MIN_GAIN = 0.002  # gain minimal de PR-AUC (validation) pour preferer une combinaison au supervise seul
RECALL_TARGET = 0.95
GRID_STEP = 0.1


def weight_grid(step: float = GRID_STEP) -> list[dict]:
    """Toutes les combinaisons (supervise, anomalie, comportement) dont la somme vaut 1."""
    k = int(round(1 / step))
    grid = []
    for i in range(k + 1):
        for j in range(k + 1 - i):
            grid.append({"supervised": i / k, "anomaly": j / k, "behavior": (k - i - j) / k})
    return grid


def choose_weights(y_val, sup, anom, beh, min_gain: float = MIN_GAIN):
    """Renvoie (poids retenus, tableau des essais). Prudence : le supervise seul est garde si le gain est faible."""
    rows = [
        {**w, "pr_auc_val": average_precision_score(y_val, combine(sup, anom, beh, w))}
        for w in weight_grid()
    ]
    table = pd.DataFrame(rows).sort_values("pr_auc_val", ascending=False).reset_index(drop=True)
    best = table.iloc[0]
    only_sup = float(table[(table["supervised"] == 1.0)]["pr_auc_val"].iloc[0])
    if best["pr_auc_val"] - only_sup < min_gain:
        chosen = {"supervised": 1.0, "anomaly": 0.0, "behavior": 0.0}
    else:
        chosen = {k: float(best[k]) for k in ("supervised", "anomaly", "behavior")}
    return chosen, table, only_sup


def level_table(levels: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for lv in LEVELS:
        m = levels == lv
        rows.append(
            {
                "niveau": lv,
                "transactions": int(m.sum()),
                "fraudes": int(y[m].sum()),
                "taux de fraude": float(y[m].mean()) if m.any() else np.nan,
                "part des fraudes": float(y[m].sum() / max(int(y.sum()), 1)),
            }
        )
    return pd.DataFrame(rows)


def plot_distribution(score_test: np.ndarray, y_test: np.ndarray, thr_mod: float, thr_high: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 100, 51)
    ax.hist(score_test[y_test == 0], bins=bins, alpha=0.6, color="#4C78A8", label="Normales")
    ax.hist(score_test[y_test == 1], bins=bins, alpha=0.7, color="#E45756", label="Fraudes")
    ax.axvline(thr_mod, color="#F2A541", ls="--", label=f"Seuil modéré ({thr_mod:.1f})")
    ax.axvline(thr_high, color="#C0392B", ls="--", label=f"Seuil élevé ({thr_high:.1f})")
    ax.set_yscale("log")
    ax.set_xlabel("Score de risque (0 à 100)")
    ax.set_ylabel("Transactions (échelle log)")
    ax.set_title("Score de risque combiné sur le jeu de test (TRANSFER et CASH_OUT)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "20_risk_score_distribution.png", dpi=130)
    plt.close(fig)
    print("Figure : 20_risk_score_distribution.png")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} introuvable. Lance d'abord : python -m fraudlens.dashboard.prepare_data")
    df = pd.read_parquet(DATA_PATH)
    val_all, test_all = df[df["split"] == "val"], df[df["split"] == "test"]
    val, test = val_all[risk_mask(val_all)], test_all[risk_mask(test_all)]
    y_val, y_test = val["isFraud"].to_numpy(), test["isFraud"].to_numpy()
    print(f"Validation : {len(val):,} transactions, {int(y_val.sum()):,} fraudes | test : {len(test):,} transactions, {int(y_test.sum()):,} fraudes")

    # 1. composantes (reference = distribution de la validation)
    ref_sup = np.quantile(val["score_supervised"], np.linspace(0, 1, 1001))
    ref_beh = np.quantile(behavior_score(val), np.linspace(0, 1, 1001))
    comp = {}
    for name, d in (("val", val), ("test", test)):
        comp[name] = {
            "supervised": ecdf_normalize(d["score_supervised"], ref_sup),
            "anomaly": d[ANOMALY_COLUMNS].to_numpy().mean(axis=1),
            "behavior": ecdf_normalize(behavior_score(d), ref_beh),
        }

    # 2. poids choisis sur la validation
    weights, trials, only_sup = choose_weights(y_val, comp["val"]["supervised"], comp["val"]["anomaly"], comp["val"]["behavior"])
    print("\n5 meilleures combinaisons (PR-AUC de validation) :")
    print(trials.head(5).round(4).to_string(index=False))
    print(f"\nSupervise seul : PR-AUC validation = {only_sup:.4f} | gain minimal exige : {MIN_GAIN}")
    print(f"Poids retenus : {weights}")

    c_val = combine(comp["val"]["supervised"], comp["val"]["anomaly"], comp["val"]["behavior"], weights)
    c_test = combine(comp["test"]["supervised"], comp["test"]["anomaly"], comp["test"]["behavior"], weights)

    # 3. calibration de Platt sur la validation
    clf = LogisticRegression(C=100.0, max_iter=1000).fit(to_logit(c_val).reshape(-1, 1), y_val)
    coef, intercept = float(clf.coef_[0, 0]), float(clf.intercept_[0])
    score_val, score_test = 100 * platt(c_val, coef, intercept), 100 * platt(c_test, coef, intercept)

    # 4. seuils (sur le score combine ; leur equivalent en score 0-100 est affiche)
    c_high = float(best_f1_threshold(y_val, c_val))
    c_mod = float(moderate_threshold(y_val, c_val, c_high, RECALL_TARGET))
    s_high, s_mod = 100 * float(platt(c_high, coef, intercept)), 100 * float(platt(c_mod, coef, intercept))
    print(f"\nSeuils : eleve = score combine >= {c_high:.4f} (score de risque {s_high:.1f}) ; "
          f"modere = >= {c_mod:.4f} (score de risque {s_mod:.1f})")

    # 5. evaluation
    levels_val, levels_test = assign_level(c_val, c_high, c_mod), assign_level(c_test, c_high, c_mod)
    candidates = {
        "Supervise seul": comp["test"]["supervised"],
        "Anomalies seules": comp["test"]["anomaly"],
        "Comportement seul": comp["test"]["behavior"],
        "Score combine retenu": c_test,
    }
    rows = []
    for name, s in candidates.items():
        rows.append({"Score": name, "PR-AUC test": average_precision_score(y_test, s), "ROC-AUC test": roc_auc_score(y_test, s)})
    comparison = pd.DataFrame(rows)
    m = compute_metrics(y_test, c_test, c_high)
    print("\n" + "=" * 90)
    print("QUALITE DES SCORES (test, TRANSFER et CASH_OUT)")
    print("=" * 90)
    print(comparison.round(4).to_string(index=False))
    print(f"\nScore combine au seuil eleve (test) : precision {m['precision']:.4f}, rappel {m['recall']:.4f}, "
          f"F1 {m['f1']:.4f}, fraudes manquees {m['fn']:,}, fausses alertes {m['fp']:,}")

    lv_val, lv_test = level_table(levels_val, y_val), level_table(levels_test, y_test)
    print("\nNiveaux de risque - VALIDATION (ou les seuils ont ete regles) :")
    print(lv_val.round(4).to_string(index=False))
    print("\nNiveaux de risque - TEST :")
    print(lv_test.round(4).to_string(index=False))
    print(f"\nCalibration : probabilite moyenne estimee sur le test = {score_test.mean() / 100:.4%} "
          f"| taux de fraude observe = {y_test.mean():.4%} (ecart attendu si le taux de fraude change dans le temps)")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([lv_val.assign(jeu="validation"), lv_test.assign(jeu="test")]).round(6).to_csv(
        REPORTS_DIR / "scoring_levels.csv", index=False, encoding="utf-8-sig"
    )
    comparison.round(6).to_csv(REPORTS_DIR / "scoring_comparison.csv", index=False, encoding="utf-8-sig")

    config = {
        "model": _model_name(),
        "scope": "TRANSFER et CASH_OUT (les autres types : score 0, niveau Faible)",
        "weights": weights,
        "weight_selection": {
            "criterion": "PR-AUC de validation",
            "min_gain_vs_supervised_only": MIN_GAIN,
            "supervised_only_pr_auc_val": only_sup,
            "best_tested_pr_auc_val": float(trials.iloc[0]["pr_auc_val"]),
        },
        "calibration": {"method": "Platt : regression logistique sur logit(score combine), validation", "coef": coef, "intercept": intercept},
        "thresholds": {
            "combined_high": c_high,
            "combined_moderate": c_mod,
            "risk_score_high": s_high,
            "risk_score_moderate": s_mod,
            "high_rule": "meilleur F1 en validation",
            "moderate_rule": f"rappel de validation >= {RECALL_TARGET:.0%}",
        },
        "reference": {"supervised": ref_sup.tolist(), "behavior": ref_beh.tolist()},
        "behavior_flags": BEHAVIOR_FLAGS,
        "random_state": RANDOM_STATE,
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nConfiguration du moteur : {CONFIG_PATH}")

    # verification : le moteur reproduit-il les valeurs calculees ici ?
    sample = val_all.sample(min(5000, len(val_all)), random_state=RANDOM_STATE)
    out = RiskScorer.from_artifacts().score(sample)
    expected = pd.Series(c_val, index=val.index).reindex(sample.index).fillna(0.0)
    diff = float(np.abs(out["combined"].to_numpy() - expected.to_numpy()).max())
    print(f"Verification du moteur sur {len(sample):,} transactions de validation : ecart maximal = {diff:.2e}")
    if diff > 1e-4:
        print("ATTENTION : le moteur ne reproduit pas exactement les valeurs calculees ; verifie les modeles sauvegardes.")

    plot_distribution(score_test, y_test, s_mod, s_high)
    print("\nRappel : un score de risque eleve n'est pas une preuve de fraude.")


def _model_name() -> str:
    import joblib

    return joblib.load(ROOT_DIR / "models_store" / "best_model.joblib")["name"]


if __name__ == "__main__":
    main()
