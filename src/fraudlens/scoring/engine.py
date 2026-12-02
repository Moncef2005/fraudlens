"""Moteur de score de risque : combine plusieurs sources en un score de 0 a 100 et un niveau de risque.

Composantes (toutes ramenees entre 0 et 1, plus c'est haut, plus c'est suspect) :
  - supervise : rang percentile du score du modele supervise (par rapport a la validation) ;
  - anomalie  : moyenne des rangs percentiles des trois detecteurs d'anomalies ;
  - comportement : rang percentile d'un indicateur simple (part de signaux : compte vide, montant = tout
    le solde, solde destinataire nul avant, solde destinataire inchange).

Combinaison : moyenne ponderee (poids choisis sur la VALIDATION), puis calibration de Platt (regression
logistique sur la validation) pour transformer le resultat en probabilite estimee, donc en score 0-100.
Niveaux : faible / modere / eleve, avec des seuils configurables (fichier scoring_config.json).

Les types sans fraude observee (CASH_IN, DEBIT, PAYMENT) ne sont pas notes : score 0, niveau faible.

Un score eleve n'est pas une preuve de fraude : c'est une aide a l'analyse.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraudlens.anomaly.detect import score_all, to_z
from fraudlens.anomaly.utils import ecdf_normalize
from fraudlens.core.config import REPORTS_DIR, ROOT_DIR
from fraudlens.features.build import FEATURE_COLUMNS

CONFIG_PATH = REPORTS_DIR / "scoring_config.json"
MODELS_DIR = ROOT_DIR / "models_store"
LEVELS = ["Faible", "Modéré", "Élevé"]
ANOMALY_MODELS = ["Isolation Forest", "Local Outlier Factor", "Autoencoder"]
BEHAVIOR_FLAGS = ["orig_emptied", "amount_equals_orig_balance", "dest_zero_before", "dest_unchanged"]
EPS = 1e-6


def risk_mask(df: pd.DataFrame) -> np.ndarray:
    """Transactions des types notes par les modeles (TRANSFER et CASH_OUT)."""
    return ((df["type_TRANSFER"] == 1) | (df["type_CASH_OUT"] == 1)).to_numpy()


def behavior_score(df: pd.DataFrame) -> np.ndarray:
    """Part des 4 signaux de comportement presents (0, 0.25, 0.5, 0.75 ou 1)."""
    return df[BEHAVIOR_FLAGS].to_numpy(dtype=float).mean(axis=1)


def combine(sup, anom, beh, weights: dict) -> np.ndarray:
    return weights["supervised"] * np.asarray(sup) + weights["anomaly"] * np.asarray(anom) + weights["behavior"] * np.asarray(beh)


def to_logit(c) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), EPS, 1 - EPS)
    return np.log(c / (1 - c))


def platt(c, coef: float, intercept: float) -> np.ndarray:
    """Probabilite estimee a partir du score combine : sigmoide(coef * logit(c) + intercept)."""
    return 1.0 / (1.0 + np.exp(-(coef * to_logit(c) + intercept)))


def assign_level(combined, thr_high: float, thr_moderate: float) -> np.ndarray:
    c = np.asarray(combined, dtype=float)
    return np.where(c >= thr_high, "Élevé", np.where(c >= thr_moderate, "Modéré", "Faible"))


class RiskScorer:
    """Calcule le score de risque (0-100) et le niveau de risque de transactions."""

    def __init__(self, config: dict, bundle: dict, anomaly: dict):
        self.config, self.model, self.anomaly = config, bundle["model"], anomaly

    @classmethod
    def from_artifacts(cls, config_path: Path = CONFIG_PATH, models_dir: Path = MODELS_DIR) -> "RiskScorer":
        for p in (config_path, models_dir / "best_model.joblib", models_dir / "anomaly_models.joblib"):
            if not Path(p).exists():
                raise FileNotFoundError(f"{p} introuvable. Lance d'abord : python -m fraudlens.scoring.fit_scoring")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls(config, joblib.load(models_dir / "best_model.joblib"), joblib.load(models_dir / "anomaly_models.joblib"))

    def components(self, features: pd.DataFrame) -> pd.DataFrame:
        """Composantes (rangs entre 0 et 1) de chaque transaction ; 0 pour les types non notes."""
        n = len(features)
        out = pd.DataFrame(0.0, index=features.index, columns=["supervised", "anomaly", "behavior"])
        out["supervised_raw"] = 0.0
        mask = risk_mask(features)
        if mask.any():
            X = features.loc[mask, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
            raw = self.model.predict_proba(X)[:, 1]
            out.loc[mask, "supervised_raw"] = raw
            out.loc[mask, "supervised"] = ecdf_normalize(raw, self.config["reference"]["supervised"])
            scores = score_all(self.anomaly["models"], to_z(self.anomaly["scaler"], X))
            ranks = [ecdf_normalize(scores[m], self.anomaly["reference_quantiles"][m]) for m in ANOMALY_MODELS]
            out.loc[mask, "anomaly"] = np.mean(ranks, axis=0)
            out.loc[mask, "behavior"] = ecdf_normalize(behavior_score(features.loc[mask]), self.config["reference"]["behavior"])
        assert len(out) == n
        return out

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        """Renvoie les composantes, le score combine, le score de risque 0-100 et le niveau."""
        comp = self.components(features)
        mask = risk_mask(features)
        cfg = self.config
        combined = np.zeros(len(features))
        combined[mask] = combine(comp.loc[mask, "supervised"], comp.loc[mask, "anomaly"], comp.loc[mask, "behavior"], cfg["weights"])
        comp["combined"] = combined
        comp["risk_score"] = np.where(mask, 100.0 * platt(combined, cfg["calibration"]["coef"], cfg["calibration"]["intercept"]), 0.0)
        level = assign_level(combined, cfg["thresholds"]["combined_high"], cfg["thresholds"]["combined_moderate"])
        comp["level"] = np.where(mask, level, "Faible")
        return comp
