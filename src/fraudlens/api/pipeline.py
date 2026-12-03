
"""Traitement d'une transaction : variables, score de risque, enregistrement des resultats et des alertes.

Flux (cahier des charges, section 9.3) :
  transaction recue -> variables calculees (dont l'historique des comptes) -> modeles -> score de risque
  -> resultats enregistres dans PostgreSQL (predictions, alertes) -> disponible pour le tableau de bord.

Les variables sont calculees avec le MEME code que pendant l'entrainement (build_features) : seules les trois
variables d'historique viennent de la table account_stats (historique des comptes AVANT la transaction).
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraudlens.api.db import (
    ENGINE_MODEL_NAME,
    Account,
    AccountStat,
    Alert,
    ModelVersion,
    Prediction,
    Transaction,
)
from fraudlens.api.schemas import TransactionIn
from fraudlens.core.config import REPORTS_DIR, ROOT_DIR
from fraudlens.explain.shap_utils import compute_shap_values, top_contributions
from fraudlens.features.build import FEATURE_COLUMNS, FEATURE_DOC, build_features

TOP_RANK = 0.99  # une composante est "signalee" si elle depasse 99 % des transactions de la validation


def account_type(account_id: str) -> str:
    return "merchant" if account_id.startswith("M") else "customer"


def ensure_accounts(session: Session, account_ids: list[str]) -> None:
    for account_id in dict.fromkeys(account_ids):
        if session.get(Account, account_id) is None:
            session.add(Account(account_id=account_id, account_type=account_type(account_id)))


def store_transaction(session: Session, data: TransactionIn) -> Transaction:
    """Enregistre une transaction recue (et ses comptes). Le commit est fait par l'appelant."""
    ensure_accounts(session, [data.source_account, data.destination_account])
    tx = Transaction(
        transaction_id=data.transaction_id,
        source_account=data.source_account,
        destination_account=data.destination_account,
        amount=data.amount,
        transaction_type=data.type,
        step=data.step,
        old_balance_orig=data.old_balance_orig,
        new_balance_orig=data.new_balance_orig,
        old_balance_dest=data.old_balance_dest,
        new_balance_dest=data.new_balance_dest,
        fraud_label=data.fraud_label,
    )
    session.add(tx)
    return tx


def compute_features(tx: Transaction, out_count: int, in_count: int, last_in_step: int | None) -> pd.DataFrame:
    """Les 28 variables d'une transaction (une ligne), identiques a celles de l'entrainement."""
    row = pd.DataFrame(
        [
            {
                "tx_id": tx.transaction_id,
                "step": tx.step,
                "type": tx.transaction_type,
                "amount": tx.amount,
                "nameOrig": tx.source_account,
                "oldbalanceOrg": tx.old_balance_orig,
                "newbalanceOrig": tx.new_balance_orig,
                "nameDest": tx.destination_account,
                "oldbalanceDest": tx.old_balance_dest,
                "newbalanceDest": tx.new_balance_dest,
                "isFraud": 0,  # placeholder : l'etiquette n'est JAMAIS utilisee comme variable
            }
        ]
    )
    feats = build_features(row)
    feats["orig_prev_count"] = out_count
    feats["dest_prev_count"] = in_count
    feats["dest_steps_since_last"] = float(tx.step - last_in_step) if last_in_step is not None else -1.0
    return feats


def explain(scorer, feats: pd.DataFrame, k: int = 5) -> dict:
    """Facteurs les plus contributifs (valeurs SHAP du modele supervise). N'est pas une preuve de fraude."""
    try:
        X = feats[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        values, unit, method = compute_shap_values(scorer.model, X, background=X)
        factors = top_contributions(values[0], X[0], FEATURE_COLUMNS, k=k)
        for f in factors:
            f["description"] = FEATURE_DOC[f["feature"]][1]
        return {"method": method, "unit": unit, "factors": factors}
    except Exception as exc:  # explication indisponible : l'alerte est quand meme creee
        return {"method": "indisponible", "unit": "", "factors": [], "error": str(exc)[:200]}


def update_stats(session: Session, tx: Transaction) -> None:
    """Met a jour l'historique des comptes APRES le calcul des variables (la transaction ne s'inclut pas elle-meme)."""
    src = session.get(AccountStat, tx.source_account)
    if src is None:
        src = AccountStat(account_id=tx.source_account, out_count=0, in_count=0)
        session.add(src)
    src.out_count += 1
    dst = src if tx.destination_account == tx.source_account else session.get(AccountStat, tx.destination_account)
    if dst is None:
        dst = AccountStat(account_id=tx.destination_account, out_count=0, in_count=0)
        session.add(dst)
    dst.in_count += 1
    dst.last_in_step = tx.step


def process_transaction(session: Session, scorer, tx: Transaction, explain_alerts: bool = True) -> dict:
    """Analyse une transaction deja enregistree et enregistre predictions, alerte et historique."""
    t0 = time.perf_counter()
    src = session.get(AccountStat, tx.source_account)
    dst = session.get(AccountStat, tx.destination_account)
    feats = compute_features(
        tx,
        src.out_count if src else 0,
        dst.in_count if dst else 0,
        dst.last_in_step if dst else None,
    )
    scored = scorer.score(feats).iloc[0]
    level, risk_score = str(scored["level"]), float(scored["risk_score"])
    components = {k: float(scored[k]) for k in ("supervised", "anomaly", "behavior", "combined")}
    latency_ms = (time.perf_counter() - t0) * 1000

    supervised_name = f"supervised:{scorer.config.get('model', 'model')}"
    session.add_all(
        [
            Prediction(transaction_id=tx.transaction_id, model_name=supervised_name,
                       prediction=int(components["supervised"] >= TOP_RANK), risk_score=100 * components["supervised"]),
            Prediction(transaction_id=tx.transaction_id, model_name="anomaly_detectors",
                       prediction=int(components["anomaly"] >= TOP_RANK), risk_score=100 * components["anomaly"]),
            Prediction(transaction_id=tx.transaction_id, model_name=ENGINE_MODEL_NAME,
                       prediction=int(level == "Élevé"), risk_score=risk_score, level=level, latency_ms=latency_ms),
        ]
    )

    explanation = None
    if level != "Faible":
        explanation = explain(scorer, feats) if explain_alerts else {"method": "non calculee", "factors": []}
        session.add(Alert(transaction_id=tx.transaction_id, risk_level=level, explanation=json.dumps(explanation, ensure_ascii=False)))

    update_stats(session, tx)
    session.commit()
    return {
        "transaction_id": tx.transaction_id,
        "risk_score": risk_score,
        "level": level,
        "components": components,
        "alert_created": explanation is not None,
        "explanation": explanation,
        "latency_ms": latency_ms,
        "already_analyzed": False,
        "features": feats,
    }


def load_result(session: Session, transaction_id: int) -> dict | None:
    """Resultat deja enregistre d'une transaction (None si elle n'a pas ete analysee)."""
    engine_row = session.scalars(
        select(Prediction).where(Prediction.transaction_id == transaction_id, Prediction.model_name == ENGINE_MODEL_NAME)
    ).first()
    if engine_row is None:
        return None
    others = session.scalars(
        select(Prediction).where(Prediction.transaction_id == transaction_id, Prediction.model_name != ENGINE_MODEL_NAME)
    ).all()
    alert = session.scalars(select(Alert).where(Alert.transaction_id == transaction_id)).first()
    return {
        "transaction_id": transaction_id,
        "risk_score": engine_row.risk_score,
        "level": engine_row.level,
        "components": {("supervised" if p.model_name.startswith("supervised") else "anomaly"): p.risk_score / 100 for p in others},
        "alert_created": alert is not None,
        "explanation": json.loads(alert.explanation) if alert else None,
        "latency_ms": engine_row.latency_ms,
        "already_analyzed": True,
    }


def register_model_version(session: Session, scorer, models_dir: Path | None = None, reports_dir: Path | None = None) -> None:
    """Enregistre la version du modele dans model_versions (une seule fois par version)."""
    models_dir = models_dir or ROOT_DIR / "models_store"
    reports_dir = reports_dir or REPORTS_DIR
    name = str(scorer.config.get("model", "model"))
    path = models_dir / "best_model.joblib"
    trained = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc) if path.exists() else datetime.now(timezone.utc)
    version = trained.strftime("%Y%m%d-%H%M")
    exists = session.scalars(select(ModelVersion).where(ModelVersion.model_name == name, ModelVersion.version == version)).first()
    if exists:
        return
    metrics = {}
    selection = reports_dir / "model_selection.json"
    if selection.exists():
        metrics = json.loads(selection.read_text(encoding="utf-8")).get("test_metrics", {})
    session.add(
        ModelVersion(
            model_name=name, version=version, training_date=trained,
            precision=metrics.get("Precision test"), recall=metrics.get("Rappel test"),
            f1_score=metrics.get("F1 test"), pr_auc=metrics.get("PR-AUC test"),
        )
    )
    session.commit()
