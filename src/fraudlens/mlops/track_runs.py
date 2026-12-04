"""Suivi des experiences et registre de modeles avec MLflow (cahier des charges, niveau 3).

Ce script NE reentraine rien : il lit les resultats deja produits (etapes 4 a 10) et les enregistre dans MLflow :
  - un run "supervise" : modele retenu, seuil, metriques du test (reports/model_selection.json + model_comparison.csv) ;
  - un run "score_combine" : poids, calibration, seuils (reports/scoring_config.json + scoring_comparison.csv) ;
  - le Model Registry : le modele est enregistre sous le nom "fraudlens-risk-engine" avec un alias.
Stockage local (aucun serveur) : base SQLite mlflow.db + dossier mlruns/ a la racine du projet.
Visualisation : mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models_store"
REMOTE_URI = os.getenv("MLFLOW_TRACKING_URI")   # ex. http://localhost:5000 : serveur MLflow (Docker) a la place de la base locale
TRACKING_URI = REMOTE_URI or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "fraudlens"
REGISTERED_NAME = "fraudlens-risk-engine"


def _clean(name: str) -> str:
    """MLflow n'accepte que lettres, chiffres et _ - . espace /"""
    return re.sub(r"[^A-Za-z0-9_\-\. /]", "_", str(name))[:240]


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _split(flat: dict) -> tuple[dict, dict]:
    """Nombres -> metriques ; textes courts -> parametres ; listes longues ignorees."""
    metrics, params = {}, {}
    for k, v in flat.items():
        if isinstance(v, bool):
            params[_clean(k)] = str(v)
        elif isinstance(v, (int, float)):
            metrics[_clean(k)] = float(v)
        elif isinstance(v, str) and len(v) <= 250:
            params[_clean(k)] = v
    return metrics, params


def _read_json(path: Path) -> dict:
    if not path.exists():
        print(f"  (absent : {path.name})")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _log_files(paths: list[Path], folder: str) -> None:
    for p in paths:
        if p.exists():
            mlflow.log_artifact(str(p), artifact_path=folder)


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        if REMOTE_URI:   # le serveur choisit lui-meme ou ranger les fichiers
            mlflow.create_experiment(EXPERIMENT)
        else:
            mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    selection = _read_json(REPORTS / "model_selection.json")
    scoring = _read_json(REPORTS / "scoring_config.json")
    if not selection and not scoring:
        sys.exit("Rien a enregistrer : lance d'abord les etapes 4 (train) et 10 (fit_scoring).")

    # 1) run du modele supervise
    sup_run_id = None
    if selection:
        with mlflow.start_run(run_name="supervise_modele_retenu") as run:
            sup_run_id = run.info.run_id
            metrics, params = _split(_flatten(selection))
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tag("etape", "4-supervise")
            _log_files([REPORTS / "model_comparison.csv", REPORTS / "model_selection.json"], "rapports")
            _log_files([MODELS / "best_model.joblib"], "models_store")
            print(f"Run supervise enregistre : {len(metrics)} metriques, {len(params)} parametres")

    # 2) run du score combine (moteur de risque)
    engine_run_id = None
    if scoring:
        scoring_light = {k: v for k, v in scoring.items() if k != "reference"}  # on n'enregistre pas les gros vecteurs
        with mlflow.start_run(run_name="score_combine") as run:
            engine_run_id = run.info.run_id
            metrics, params = _split(_flatten(scoring_light))
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tag("etape", "10-score-combine")
            _log_files([REPORTS / "scoring_config.json", REPORTS / "scoring_comparison.csv",
                        REPORTS / "scoring_levels.csv"], "rapports")
            _log_files([MODELS / "best_model.joblib", MODELS / "anomaly_models.joblib"], "models_store")
            print(f"Run score_combine enregistre : {len(metrics)} metriques, {len(params)} parametres")

    # 3) Model Registry : le moteur = modele supervise + modeles d'anomalie + configuration
    run_id = engine_run_id or sup_run_id
    client = MlflowClient()
    try:
        client.create_registered_model(
            REGISTERED_NAME, description="Moteur de risque FraudLens (supervise + anomalies + graphe)")
    except mlflow.exceptions.MlflowException:
        pass  # existe deja
    run = client.get_run(run_id)
    mv = client.create_model_version(
        name=REGISTERED_NAME, source=f"{run.info.artifact_uri}/models_store", run_id=run_id,
        description="Version enregistree depuis models_store/ (best_model + anomaly_models)")
    client.set_registered_model_alias(REGISTERED_NAME, "production", mv.version)
    print(f"\nModel Registry : {REGISTERED_NAME} version {mv.version} (alias 'production')")
    if REMOTE_URI:
        print(f"Visualiser : {REMOTE_URI}")
    else:
        print("Visualiser : mlflow ui --backend-store-uri sqlite:///mlflow.db  puis http://localhost:5000")


if __name__ == "__main__":
    main()
