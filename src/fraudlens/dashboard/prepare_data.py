"""Prepare les donnees du tableau de bord : transactions de validation et de test, avec leurs scores.

Les transactions du jeu d'entrainement ne sont pas affichees : le modele les a deja vues.
Regle appliquee : les types sans fraude observee (CASH_IN, DEBIT, PAYMENT) ne sont pas notes par les
modeles et recoivent un score nul (risque faible).

Usage :
    python -m fraudlens.dashboard.prepare_data
"""
import json

import joblib
import numpy as np
import pandas as pd

from fraudlens.anomaly.detect import score_all, to_z
from fraudlens.anomaly.utils import ecdf_normalize
from fraudlens.core.config import PROCESSED_DIR, REPORTS_DIR, ROOT_DIR
from fraudlens.dashboard.logic import assign_risk_level, moderate_threshold, risk_only
from fraudlens.features.build import FEATURE_COLUMNS, TYPES
from fraudlens.scoring.engine import RiskScorer

MODELS_DIR = ROOT_DIR / "models_store"
DATA_PATH = PROCESSED_DIR / "dashboard_scored.parquet"
META_PATH = REPORTS_DIR / "dashboard_meta.json"
RECALL_TARGET = 0.95
ANOMALY_COLUMNS = {
    "Isolation Forest": "anom_iforest",
    "Local Outlier Factor": "anom_lof",
    "Autoencoder": "anom_ae",
}


def load_split(split: str) -> pd.DataFrame:
    feats_path = PROCESSED_DIR / f"features_{split}.parquet"
    raw_path = PROCESSED_DIR / f"{split}.parquet"
    for p in (feats_path, raw_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} introuvable. Lance d'abord les etapes precedentes (prepare, build).")
    feats = pd.read_parquet(feats_path)
    names = pd.read_parquet(raw_path, columns=["tx_id", "nameOrig", "nameDest"])
    out = feats.merge(names, on="tx_id", how="left")
    out["split"] = split
    return out


def main() -> None:
    for p in (MODELS_DIR / "best_model.joblib", MODELS_DIR / "anomaly_models.joblib"):
        if not p.exists():
            raise FileNotFoundError(f"{p} introuvable. Lance d'abord les etapes 5 (models.train) et 6 (anomaly.detect).")
    bundle = joblib.load(MODELS_DIR / "best_model.joblib")
    anomaly = joblib.load(MODELS_DIR / "anomaly_models.joblib")
    model, thr_high = bundle["model"], float(bundle["threshold"])

    df = pd.concat([load_split("val"), load_split("test")], ignore_index=True)
    type_cols = [f"type_{t}" for t in TYPES]
    df["type"] = df[type_cols].idxmax(axis=1).str.replace("type_", "", regex=False)
    print(f"Transactions chargees : {len(df):,} (validation : {(df['split'] == 'val').sum():,} | test : {(df['split'] == 'test').sum():,})")

    risk_mask = ((df["type_TRANSFER"] == 1) | (df["type_CASH_OUT"] == 1)).to_numpy()
    X = df.loc[risk_mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    print(f"Transactions notees par les modeles (TRANSFER et CASH_OUT) : {int(risk_mask.sum()):,}")

    score = np.zeros(len(df))
    score[risk_mask] = model.predict_proba(X)[:, 1]
    df["score_supervised"] = score

    anomaly_scores = score_all(anomaly["models"], to_z(anomaly["scaler"], X))
    for name, col in ANOMALY_COLUMNS.items():
        arr = np.zeros(len(df))
        arr[risk_mask] = ecdf_normalize(anomaly_scores[name], anomaly["reference_quantiles"][name])
        df[col] = arr
    df["anom_max"] = df[list(ANOMALY_COLUMNS.values())].max(axis=1)

    # Score de risque combine (0-100) : meme moteur que l'API (etape 10)
    comp = RiskScorer.from_artifacts().score(df[FEATURE_COLUMNS])
    df["risk_score"] = comp["risk_score"].to_numpy()
    df["risk_level"] = comp["level"].to_numpy()

    # Seuils : eleve = seuil du modele (meilleur F1 en validation) ; modere = rappel de validation >= 95 %
    val_risk = risk_only(df[df["split"] == "val"])
    thr_mod = moderate_threshold(val_risk["isFraud"], val_risk["score_supervised"], thr_high, RECALL_TARGET)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA_PATH, index=False)

    meta = {
        "model": bundle["name"],
        "scope": bundle.get("scope", "TRANSFER et CASH_OUT"),
        "threshold_high": thr_high,
        "threshold_moderate": thr_mod,
        "moderate_rule": f"rappel de validation >= {RECALL_TARGET:.0%}",
        "n_rows": int(len(df)),
        "step_min": int(df["step"].min()),
        "step_max": int(df["step"].max()),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    levels = assign_risk_level(df["score_supervised"], thr_high, thr_mod)
    print(f"\nModele : {bundle['name']} | seuil eleve : {thr_high:.4f} | seuil modere : {thr_mod:.4f} ({meta['moderate_rule']})")
    for split in ("val", "test"):
        m = (df["split"] == split).to_numpy()
        fr = df["isFraud"].to_numpy() == 1
        high = levels == "Élevé"
        print(
            f"  {split:<5} signalees (eleve) : {int((high & m).sum()):>6,} | fraudes : {int((fr & m).sum()):>5,} | "
            f"fraudes parmi les signalees : {int((high & fr & m).sum()):>5,}"
        )
    print(f"\nDonnees du tableau de bord : {DATA_PATH}")
    print(f"Metadonnees : {META_PATH}")


if __name__ == "__main__":
    main()
