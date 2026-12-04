
"""API FastAPI de FraudLens AI (cahier des charges, section 9.4).

Endpoints :
  POST /transactions        recevoir (enregistrer) une transaction
  POST /predict             analyser une transaction : score de risque, niveau, explication
  GET  /transactions        consulter les transactions (avec leur score)
  GET  /transactions/{id}   consulter une transaction precise
  GET  /alerts              consulter les alertes
  GET  /metrics             indicateurs globaux (volumes, latence, erreurs, performance si etiquettes)
  GET  /health              etat de l'application

Securite : si la variable d'environnement FRAUDLENS_API_KEY est definie, l'en-tete X-API-Key est obligatoire
(sauf pour /health). Un score eleve n'est pas une preuve de fraude : c'est une aide a l'analyse.

Lancement :
    uvicorn fraudlens.api.main:app --reload
"""
import json
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from fraudlens.api.db import (
    ENGINE_MODEL_NAME,
    Alert,
    Base,
    Prediction,
    ProcessingError,
    Transaction,
    make_engine,
    make_session_factory,
)
from fraudlens.api.pipeline import (
    load_result,
    process_transaction,
    register_model_version,
    store_transaction,
)
from fraudlens.api.schemas import PredictRequest, TransactionIn
from fraudlens.api.cache import METRICS_TTL_SECONDS, cached_json
from fraudlens.api.alerts import register_alert_routes
from fraudlens.api.auth import bootstrap_admin, check_access, register_auth_routes
from fraudlens.scoring.engine import RiskScorer

LEVELS = ("Faible", "Modéré", "Élevé")


def create_app(engine=None, scorer=None) -> FastAPI:
    """Cree l'application. engine et scorer peuvent etre fournis (tests) ; sinon ils sont charges au demarrage."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db_engine = engine or make_engine()
        Base.metadata.create_all(db_engine)
        app.state.engine = db_engine
        app.state.session_factory = make_session_factory(db_engine)
        bootstrap_admin(app.state.session_factory)
        app.state.scorer, app.state.scorer_error = scorer, None
        if scorer is None:
            try:
                app.state.scorer = RiskScorer.from_artifacts()
            except Exception as exc:  # l'API demarre, /predict repond 503 et /health signale le probleme
                app.state.scorer_error = str(exc)
        if app.state.scorer is not None:
            with app.state.session_factory() as session:
                register_model_version(session, app.state.scorer)
        yield
        if engine is None:
            db_engine.dispose()

    app = FastAPI(title="FraudLens AI", version="1.0", lifespan=lifespan,
                  description="Detection de fraude financiere : un score eleve n'est pas une preuve de fraude.")

    def get_session(request: Request):
        with request.app.state.session_factory() as session:
            yield session

    def require_key(request: Request, x_api_key: str | None = Header(default=None),
                    authorization: str | None = Header(default=None)) -> None:
        check_access(request, x_api_key, authorization)

    def tx_dict(tx: Transaction) -> dict:
        return {
            "transaction_id": tx.transaction_id, "step": tx.step, "type": tx.transaction_type, "amount": tx.amount,
            "source_account": tx.source_account, "destination_account": tx.destination_account,
            "old_balance_orig": tx.old_balance_orig, "new_balance_orig": tx.new_balance_orig,
            "old_balance_dest": tx.old_balance_dest, "new_balance_dest": tx.new_balance_dest,
            "transaction_date": tx.transaction_date, "fraud_label": tx.fraud_label,
        }

    @app.get("/health")
    def health(request: Request):
        db_ok = True
        try:
            with request.app.state.session_factory() as session:
                session.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
        scorer_ok = request.app.state.scorer is not None
        return {
            "status": "ok" if db_ok and scorer_ok else "degraded",
            "database": "up" if db_ok else "down",
            "model_loaded": scorer_ok,
            "model": request.app.state.scorer.config.get("model") if scorer_ok else None,
            "model_error": request.app.state.scorer_error,
        }

    @app.post("/transactions", status_code=201, dependencies=[Depends(require_key)])
    def receive_transaction(data: TransactionIn, session=Depends(get_session)):
        if session.get(Transaction, data.transaction_id) is not None:
            raise HTTPException(status_code=409, detail=f"La transaction {data.transaction_id} existe deja.")
        store_transaction(session, data)
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            raise HTTPException(status_code=409, detail=f"La transaction {data.transaction_id} existe deja.")
        return {"transaction_id": data.transaction_id, "status": "stored"}

    @app.post("/predict", dependencies=[Depends(require_key)])
    def predict(body: PredictRequest, request: Request, session=Depends(get_session)):
        scorer_obj = request.app.state.scorer
        if scorer_obj is None:
            raise HTTPException(status_code=503, detail=f"Modele indisponible : {request.app.state.scorer_error}")
        if body.transaction is not None:
            tx_id = body.transaction.transaction_id
            if session.get(Transaction, tx_id) is None:
                store_transaction(session, body.transaction)
                session.flush()
        else:
            tx_id = body.transaction_id
        tx = session.get(Transaction, tx_id)
        if tx is None:
            raise HTTPException(status_code=404, detail=f"Transaction {tx_id} introuvable.")
        done = load_result(session, tx_id)
        if done is not None:  # deja analysee : on ne la compte pas deux fois dans l'historique des comptes
            session.rollback()
            return done
        try:
            result = process_transaction(session, scorer_obj, tx)
        except Exception as exc:
            session.rollback()
            session.add(ProcessingError(transaction_id=tx_id, error=str(exc)[:500]))
            session.commit()
            raise HTTPException(status_code=500, detail=f"Erreur de traitement : {exc}")
        result.pop("features", None)
        return result

    @app.get("/transactions", dependencies=[Depends(require_key)])
    def list_transactions(
        session=Depends(get_session),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        level: str | None = Query(None, description="Faible, Modéré ou Élevé"),
        min_score: float | None = Query(None, ge=0, le=100),
    ):
        if level is not None and level not in LEVELS:
            raise HTTPException(status_code=422, detail=f"level doit etre l'un de {LEVELS}")
        query = select(Transaction, Prediction.risk_score, Prediction.level).outerjoin(
            Prediction, (Prediction.transaction_id == Transaction.transaction_id) & (Prediction.model_name == ENGINE_MODEL_NAME)
        )
        if level is not None:
            query = query.where(Prediction.level == level)
        if min_score is not None:
            query = query.where(Prediction.risk_score >= min_score)
        total = session.scalar(select(func.count()).select_from(query.subquery()))
        rows = session.execute(query.order_by(Transaction.transaction_id.desc()).limit(limit).offset(offset)).all()
        return {
            "total": total, "limit": limit, "offset": offset,
            "items": [{**tx_dict(tx), "risk_score": score, "level": lvl} for tx, score, lvl in rows],
        }

    @app.get("/transactions/{transaction_id}", dependencies=[Depends(require_key)])
    def get_transaction(transaction_id: int, session=Depends(get_session)):
        tx = session.get(Transaction, transaction_id)
        if tx is None:
            raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} introuvable.")
        preds = session.scalars(select(Prediction).where(Prediction.transaction_id == transaction_id)).all()
        alert = session.scalars(select(Alert).where(Alert.transaction_id == transaction_id)).first()
        return {
            **tx_dict(tx),
            "predictions": [
                {"model_name": p.model_name, "prediction": p.prediction, "risk_score": p.risk_score, "level": p.level,
                 "latency_ms": p.latency_ms, "prediction_date": p.prediction_date}
                for p in preds
            ],
            "alert": None if alert is None else {
                "alert_id": alert.alert_id, "risk_level": alert.risk_level, "alert_status": alert.alert_status,
                "creation_date": alert.creation_date, "explanation": json.loads(alert.explanation),
            },
        }

    @app.get("/alerts", dependencies=[Depends(require_key)])
    def list_alerts(
        session=Depends(get_session),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        level: str | None = Query(None, description="Modéré ou Élevé"),
        status: str | None = Query(None),
    ):
        if level is not None and level not in LEVELS:
            raise HTTPException(status_code=422, detail=f"level doit etre l'un de {LEVELS}")
        query = select(Alert, Transaction).join(Transaction, Transaction.transaction_id == Alert.transaction_id)
        if level is not None:
            query = query.where(Alert.risk_level == level)
        if status is not None:
            query = query.where(Alert.alert_status == status)
        total = session.scalar(select(func.count()).select_from(query.subquery()))
        rows = session.execute(query.order_by(Alert.creation_date.desc(), Alert.alert_id.desc()).limit(limit).offset(offset)).all()
        return {
            "total": total,
            "items": [
                {"alert_id": a.alert_id, "transaction_id": a.transaction_id, "risk_level": a.risk_level,
                 "alert_status": a.alert_status, "creation_date": a.creation_date, "type": t.transaction_type,
                 "amount": t.amount, "step": t.step, "explanation": json.loads(a.explanation)}
                for a, t in rows
            ],
        }

    @app.get("/metrics", dependencies=[Depends(require_key)])
    def metrics(session=Depends(get_session)):
        return cached_json("fraudlens:metrics", METRICS_TTL_SECONDS, lambda: compute_metrics(session))

    def compute_metrics(session):
        n_tx = session.scalar(select(func.count()).select_from(Transaction))
        engine_rows = select(Prediction).where(Prediction.model_name == ENGINE_MODEL_NAME).subquery()
        n_analyzed = session.scalar(select(func.count()).select_from(engine_rows))
        by_level = dict(session.execute(select(Prediction.level, func.count()).where(
            Prediction.model_name == ENGINE_MODEL_NAME).group_by(Prediction.level)).all())
        latencies = [x for (x,) in session.execute(
            select(Prediction.latency_ms).where(Prediction.model_name == ENGINE_MODEL_NAME, Prediction.latency_ms.is_not(None))
            .order_by(Prediction.prediction_id.desc()).limit(10000)).all()]
        n_errors = session.scalar(select(func.count()).select_from(ProcessingError))
        labelled = session.execute(
            select(Transaction.fraud_label, Prediction.prediction).join(
                Prediction, (Prediction.transaction_id == Transaction.transaction_id) & (Prediction.model_name == ENGINE_MODEL_NAME)
            ).where(Transaction.fraud_label.is_not(None))
        ).all()
        evaluation = None
        if labelled:
            y = np.array([a for a, _ in labelled])
            p = np.array([b for _, b in labelled])
            tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
            evaluation = {
                "labelled_transactions": len(labelled), "true_fraud": int(y.sum()), "flagged_high": int(p.sum()),
                "true_positives": tp, "false_positives": fp, "false_negatives": fn,
                "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            }
        return {
            "transactions": n_tx, "analyzed": n_analyzed,
            "by_level": {lv: by_level.get(lv, 0) for lv in LEVELS},
            "flagged_share": (by_level.get("Élevé", 0) / n_analyzed) if n_analyzed else None,
            "errors": n_errors,
            "error_rate": n_errors / (n_analyzed + n_errors) if (n_analyzed + n_errors) else None,
            "latency_ms": None if not latencies else {
                "mean": float(np.mean(latencies)), "p95": float(np.percentile(latencies, 95)), "max": float(np.max(latencies)),
                "sample": len(latencies),
            },
            "evaluation_on_labelled": evaluation,
        }

    register_alert_routes(app, get_session, require_key)
    register_auth_routes(app, get_session)
    return app


app = create_app()
