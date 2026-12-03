$ErrorActionPreference='Stop'
Set-Location C:\Projects\fraudlens
$u=New-Object System.Text.UTF8Encoding($false)
New-Item -ItemType Directory -Force src\fraudlens\api,src\fraudlens\streaming | Out-Null
$p='src\fraudlens\api\db.py'
$c=@'
"""Base de donnees PostgreSQL : les 5 tables du cahier des charges (section 16) et 2 tables auxiliaires.

Tables du cahier des charges :
  accounts, transactions, predictions, alerts, model_versions.
Tables auxiliaires (necessaires au fonctionnement, signalees comme telles) :
  account_stats      : historique recent des comptes (nombre de transactions, derniere reception), utilise pour
                       calculer les variables d'historique en temps reel ;
  processing_errors  : erreurs de traitement (pour mesurer le taux d'erreur).

Connexion : variable d'environnement DATABASE_URL, ou POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_HOST /
POSTGRES_PORT / POSTGRES_DB. Pour un essai sans PostgreSQL : DATABASE_URL=sqlite:///fraudlens_dev.db
"""
import os
from datetime import datetime, timezone

from sqlalchemy import BigInteger, DateTime, Float, ForeignKey, Index, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

ENGINE_MODEL_NAME = "risk_engine"  # nom du modele "score de risque combine" dans la table predictions


def now() -> datetime:
    return datetime.now(timezone.utc)


def database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if url:
        return url
    user = os.getenv("POSTGRES_USER", "fraudlens")
    password = os.getenv("POSTGRES_PASSWORD", "fraudlens")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    name = os.getenv("POSTGRES_DB", "fraudlens")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"


def make_engine(url: str | None = None):
    return create_engine(url or database_url(), pool_pre_ping=True)


def make_session_factory(engine) -> sessionmaker:
    return sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Account(Base):
    __tablename__ = "accounts"

    account_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    account_type: Mapped[str] = mapped_column(String(16))  # customer ou merchant
    creation_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    status: Mapped[str] = mapped_column(String(16), default="active")


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    source_account: Mapped[str] = mapped_column(String(32), index=True)
    destination_account: Mapped[str] = mapped_column(String(32), index=True)
    amount: Mapped[float] = mapped_column(Float)
    transaction_type: Mapped[str] = mapped_column(String(16))
    step: Mapped[int] = mapped_column(Integer)  # heure de la simulation
    transaction_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    old_balance_orig: Mapped[float] = mapped_column(Float)
    new_balance_orig: Mapped[float] = mapped_column(Float)
    old_balance_dest: Mapped[float] = mapped_column(Float)
    new_balance_dest: Mapped[float] = mapped_column(Float)
    fraud_label: Mapped[int | None] = mapped_column(Integer, nullable=True)  # connue seulement en simulation


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (Index("ix_predictions_tx_model", "transaction_id", "model_name"),)

    prediction_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("transactions.transaction_id"), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    prediction: Mapped[int] = mapped_column(Integer)  # 1 = signalee
    risk_score: Mapped[float] = mapped_column(Float)  # 0 a 100
    prediction_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    level: Mapped[str | None] = mapped_column(String(16), nullable=True)  # renseigne pour risk_engine
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)  # renseigne pour risk_engine


class Alert(Base):
    __tablename__ = "alerts"

    alert_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("transactions.transaction_id"), unique=True)
    risk_level: Mapped[str] = mapped_column(String(16), index=True)
    alert_status: Mapped[str] = mapped_column(String(16), default="open")
    explanation: Mapped[str] = mapped_column(Text)  # JSON : facteurs les plus contributifs (SHAP)
    creation_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    model_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(32))
    training_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    pr_auc: Mapped[float | None] = mapped_column(Float, nullable=True)


class AccountStat(Base):
    __tablename__ = "account_stats"

    account_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    out_count: Mapped[int] = mapped_column(Integer, default=0)  # transactions envoyees
    in_count: Mapped[int] = mapped_column(Integer, default=0)  # transactions recues
    last_in_step: Mapped[int | None] = mapped_column(Integer, nullable=True)  # step de la derniere reception


class ProcessingError(Base):
    __tablename__ = "processing_errors"

    error_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    transaction_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    error: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
'@
[IO.File]::WriteAllText((Join-Path (Get-Location) $p),$c+"`n",$u)
Write-Host 'OK src/fraudlens/api/db.py'
$p='src\fraudlens\api\schemas.py'
$c=@'
"""Schemas de l'API : validation des entrees (cahier des charges : validation des entrees de l'API)."""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


class TransactionIn(BaseModel):
    transaction_id: int = Field(ge=0, description="Identifiant unique de la transaction")
    step: int = Field(ge=0, description="Heure de la simulation (ordre chronologique)")
    type: TransactionType
    amount: float = Field(ge=0)
    source_account: str = Field(min_length=1, max_length=32)
    destination_account: str = Field(min_length=1, max_length=32)
    old_balance_orig: float = Field(ge=0)
    new_balance_orig: float = Field(ge=0)
    old_balance_dest: float = Field(ge=0)
    new_balance_dest: float = Field(ge=0)
    fraud_label: int | None = Field(default=None, ge=0, le=1, description="Connue seulement en simulation")


class PredictRequest(BaseModel):
    """Soit l'identifiant d'une transaction deja recue, soit une transaction complete (exactement l'un des deux)."""

    transaction_id: int | None = Field(default=None, ge=0)
    transaction: TransactionIn | None = None

    @model_validator(mode="after")
    def exactly_one(self):
        if (self.transaction_id is None) == (self.transaction is None):
            raise ValueError("Fournir soit transaction_id, soit transaction (exactement l'un des deux).")
        return self
'@
[IO.File]::WriteAllText((Join-Path (Get-Location) $p),$c+"`n",$u)
Write-Host 'OK src/fraudlens/api/schemas.py'
$p='src\fraudlens\api\pipeline.py'
$c=@'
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
'@
[IO.File]::WriteAllText((Join-Path (Get-Location) $p),$c+"`n",$u)
Write-Host 'OK src/fraudlens/api/pipeline.py'
$p='src\fraudlens\api\main.py'
$c=@'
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

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        expected = os.getenv("FRAUDLENS_API_KEY")
        if expected and x_api_key != expected:
            raise HTTPException(status_code=401, detail="Cle d'API absente ou invalide (en-tete X-API-Key).")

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

    return app


app = create_app()
'@
[IO.File]::WriteAllText((Join-Path (Get-Location) $p),$c+"`n",$u)
Write-Host 'OK src/fraudlens/api/main.py'
$p='src\fraudlens\streaming\simulator.py'
$c=@'
"""Simulateur de transactions en temps reel (cahier des charges, section 9.3, niveau 2).

Il rejoue les transactions de la periode de TEST, une par une et dans l'ordre chronologique :
  1. une transaction simulee est generee ;
  2. ses variables sont calculees (dont l'historique des comptes) ;
  3. le moteur de scoring calcule le risque ;
  4. les resultats (predictions, alertes) sont enregistres dans PostgreSQL.
Le tableau de bord et l'API (GET /alerts, GET /metrics) lisent ensuite ces resultats.

(Kafka et Redis sont prevus au niveau 3 : ils remplaceront la lecture directe et la table account_stats.)

Historique de depart : avant de rejouer le test, on charge dans account_stats l'historique des comptes concernes
a partir des periodes d'entrainement et de validation, comme un systeme deja en service.

Usage :
    python -m fraudlens.streaming.simulator --limit 2000 --reset
Options : --limit N (nombre de transactions), --rate R (transactions par seconde, 0 = le plus vite possible),
          --reset (vide les tables avant de commencer), --check N (compare les variables recalculees a l'entrainement).
"""
import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from fraudlens.api.db import Base, AccountStat, ProcessingError, Transaction, make_engine, make_session_factory
from fraudlens.api.pipeline import process_transaction, register_model_version, store_transaction
from fraudlens.api.schemas import TransactionIn
from fraudlens.core.config import PROCESSED_DIR
from fraudlens.features.build import FEATURE_COLUMNS
from fraudlens.scoring.engine import RiskScorer

RAW_COLUMNS = ["tx_id", "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
               "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud"]


def load_stream(limit: int) -> pd.DataFrame:
    path = PROCESSED_DIR / "test.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lance d'abord : python -m fraudlens.data.prepare")
    df = pd.read_parquet(path, columns=RAW_COLUMNS).sort_values("tx_id").head(limit).reset_index(drop=True)
    df["type"] = df["type"].astype(str)
    return df


def build_history(accounts: set[str]) -> list[dict]:
    """Historique (avant la periode de test) des comptes qui apparaitront dans le flux."""
    parts = []
    for split in ("train", "val"):
        path = PROCESSED_DIR / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} introuvable. Lance d'abord : python -m fraudlens.data.prepare")
        df = pd.read_parquet(path, columns=["step", "nameOrig", "nameDest"])
        parts.append(df[df["nameOrig"].isin(accounts) | df["nameDest"].isin(accounts)])
    hist = pd.concat(parts, ignore_index=True)
    out_counts = hist[hist["nameOrig"].isin(accounts)].groupby("nameOrig").size()
    received = hist[hist["nameDest"].isin(accounts)].groupby("nameDest")["step"].agg(["size", "max"])
    rows = []
    for account in sorted(set(out_counts.index) | set(received.index)):
        has_in = account in received.index
        rows.append(
            {
                "account_id": str(account),
                "out_count": int(out_counts.get(account, 0)),
                "in_count": int(received.loc[account, "size"]) if has_in else 0,
                "last_in_step": int(received.loc[account, "max"]) if has_in else None,
            }
        )
    return rows


def to_event(row) -> TransactionIn:
    return TransactionIn(
        transaction_id=int(row.tx_id), step=int(row.step), type=row.type, amount=float(row.amount),
        source_account=str(row.nameOrig), destination_account=str(row.nameDest),
        old_balance_orig=float(row.oldbalanceOrg), new_balance_orig=float(row.newbalanceOrig),
        old_balance_dest=float(row.oldbalanceDest), new_balance_dest=float(row.newbalanceDest),
        fraud_label=int(row.isFraud),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Simulateur de transactions en temps reel")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--rate", type=float, default=0.0)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--check", type=int, default=300)
    args = parser.parse_args(argv)

    scorer = RiskScorer.from_artifacts()
    engine = make_engine()
    if args.reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    make_session = make_session_factory(engine)

    stream = load_stream(args.limit)
    print(f"Flux : {len(stream):,} transactions (steps {int(stream['step'].min())} a {int(stream['step'].max())}) | base : {engine.url.render_as_string(hide_password=True)}")

    with make_session() as session:
        register_model_version(session, scorer)
        already = session.scalar(select(func.count()).select_from(AccountStat))
        if already:
            print(f"Historique des comptes deja present ({already:,} comptes) : chargement ignore (utilise --reset pour repartir de zero).")
        else:
            t0 = time.perf_counter()
            history = build_history(set(stream["nameOrig"]) | set(stream["nameDest"]))
            session.bulk_insert_mappings(AccountStat, history)
            session.commit()
            print(f"Historique de depart charge : {len(history):,} comptes en {time.perf_counter() - t0:.0f} s")

        expected = None
        if args.check > 0:
            feats_path = PROCESSED_DIR / "features_test.parquet"
            if feats_path.exists():
                expected = pd.read_parquet(feats_path, columns=["tx_id"] + FEATURE_COLUMNS).set_index("tx_id")

        levels, latencies, errors, labelled = Counter(), [], 0, []
        diffs = np.zeros(len(FEATURE_COLUMNS))
        n_checked = 0
        start = time.perf_counter()
        for i, row in enumerate(stream.itertuples(index=False), start=1):
            t_event = time.perf_counter()
            try:
                event = to_event(row)
                if session.get(Transaction, event.transaction_id) is not None:
                    continue  # deja rejouee (relance sans --reset)
                tx = store_transaction(session, event)
                result = process_transaction(session, scorer, tx)
            except Exception as exc:  # une erreur n'arrete pas le flux
                session.rollback()
                session.add(ProcessingError(transaction_id=int(row.tx_id), error=str(exc)[:500]))
                session.commit()
                errors += 1
                continue
            latencies.append((time.perf_counter() - t_event) * 1000)
            levels[result["level"]] += 1
            labelled.append((int(row.isFraud), int(result["level"] == "Élevé")))
            if expected is not None and n_checked < args.check and int(row.tx_id) in expected.index:
                got = result["features"][FEATURE_COLUMNS].to_numpy(dtype=np.float64)[0]
                want = expected.loc[int(row.tx_id), FEATURE_COLUMNS].to_numpy(dtype=np.float64)
                diffs = np.maximum(diffs, np.abs(got - want) / (1.0 + np.abs(want)))
                n_checked += 1
            if args.rate > 0:
                time.sleep(max(0.0, 1.0 / args.rate - (time.perf_counter() - t_event)))
            if i % 500 == 0:
                print(f"  {i:>7,} transactions traitees | alertes elevees : {levels['Élevé']:,} | erreurs : {errors}")
        elapsed = time.perf_counter() - start

    n = len(latencies)
    print("\n" + "=" * 80)
    print("RESULTATS DE LA SIMULATION")
    print("=" * 80)
    print(f"Transactions traitees : {n:,} | erreurs : {errors} | duree : {elapsed:.1f} s | debit : {n / max(elapsed, 1e-9):.1f} transactions/s")
    if n:
        lat = np.array(latencies)
        print(f"Latence de bout en bout (ms) : moyenne {lat.mean():.1f} | mediane {np.median(lat):.1f} | 95e percentile {np.percentile(lat, 95):.1f} | max {lat.max():.1f}")
        print(f"Niveaux de risque : {dict(levels)}")
        y = np.array([a for a, _ in labelled])
        p = np.array([b for _, b in labelled])
        tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
        print(f"Au niveau eleve : fraudes reelles {int(y.sum())} | trouvees {tp} | fausses alertes {fp} | manquees {fn}")
    if n_checked:
        worst = int(np.argmax(diffs))
        print(f"\nVerification de coherence : {n_checked} transactions, ecart relatif maximal des 28 variables = {diffs.max():.2e} "
              f"(variable : {FEATURE_COLUMNS[worst]})")
        print("Les variables recalculees en temps reel sont identiques a celles de l'entrainement." if diffs.max() < 1e-4
              else "ATTENTION : certaines variables different de celles de l'entrainement ; verifie l'historique de depart.")
    print("\nConsulte les resultats avec l'API : GET /alerts, GET /metrics (uvicorn fraudlens.api.main:app).")


if __name__ == "__main__":
    main()
'@
[IO.File]::WriteAllText((Join-Path (Get-Location) $p),$c+"`n",$u)
Write-Host 'OK src/fraudlens/streaming/simulator.py'
$p='tests\test_api.py'
$c=@'
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.pool import StaticPool

from fraudlens.api.db import AccountStat, Alert, Base, Prediction, Transaction, make_session_factory
from fraudlens.api.main import create_app
from fraudlens.api.pipeline import process_transaction, store_transaction
from fraudlens.api.schemas import TransactionIn
from fraudlens.features.build import FEATURE_COLUMNS

lgb = pytest.importorskip("lightgbm")


class FakeScorer:
    """Faux moteur de scoring : compte vide sur TRANSFER/CASH_OUT => Eleve ; gros montant => Modere."""

    def __init__(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, len(FEATURE_COLUMNS))).astype(np.float32)
        y = (X[:, FEATURE_COLUMNS.index("orig_emptied")] > 0.5).astype(int)
        self.model = lgb.LGBMClassifier(n_estimators=10, verbose=-1, random_state=0).fit(X, y)
        self.config = {"model": "fake-model"}

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        r = feats.iloc[0]
        risky = r["type_TRANSFER"] == 1 or r["type_CASH_OUT"] == 1
        if risky and r["orig_emptied"] == 1:
            level, score, sup = "Élevé", 90.0, 0.995
        elif risky and r["amount"] > 100000:
            level, score, sup = "Modéré", 40.0, 0.9
        else:
            level, score, sup = "Faible", 1.0 if risky else 0.0, 0.1 if risky else 0.0
        return pd.DataFrame([{"supervised": sup, "anomaly": 0.5, "behavior": 0.5, "combined": score / 100,
                              "risk_score": score, "level": level}])


def make_engine_for(kind: str):
    if kind == "sqlite":
        return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return create_engine(os.environ["TEST_DATABASE_URL"])


PARAMS = ["sqlite"] + (["postgres"] if os.getenv("TEST_DATABASE_URL") else [])


@pytest.fixture(params=PARAMS)
def engine(request):
    eng = make_engine_for(request.param)
    Base.metadata.drop_all(eng)
    yield eng
    Base.metadata.drop_all(eng)
    eng.dispose()


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine=engine, scorer=FakeScorer())) as c:
        yield c


def tx(tid, type_="TRANSFER", amount=500.0, old_o=500.0, new_o=0.0, dest="D1", step=10, label=None, src=None, old_d=0.0, new_d=500.0):
    return {"transaction_id": tid, "step": step, "type": type_, "amount": amount, "source_account": src or f"C{tid}",
            "destination_account": dest, "old_balance_orig": old_o, "new_balance_orig": new_o,
            "old_balance_dest": old_d, "new_balance_dest": new_d, "fraud_label": label}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "up" and body["model_loaded"] and body["model"] == "fake-model"


def test_receive_transaction_validation_and_duplicates(client):
    assert client.post("/transactions", json=tx(1)).status_code == 201
    assert client.post("/transactions", json=tx(1)).status_code == 409
    assert client.post("/transactions", json=tx(2, amount=-5)).status_code == 422
    assert client.post("/transactions", json=tx(3, type_="BITCOIN")).status_code == 422


def test_predict_creates_predictions_alert_and_explanation(client):
    r = client.post("/predict", json={"transaction": tx(10, label=1)})
    assert r.status_code == 200
    body = r.json()
    assert body["level"] == "Élevé" and body["alert_created"] and body["risk_score"] == 90.0
    assert body["explanation"]["factors"], "l'explication SHAP doit contenir des facteurs"
    assert set(body["components"]) == {"supervised", "anomaly", "behavior", "combined"}

    alerts = client.get("/alerts").json()
    assert alerts["total"] == 1 and alerts["items"][0]["transaction_id"] == 10
    assert client.get("/alerts", params={"level": "Modéré"}).json()["total"] == 0

    detail = client.get("/transactions/10").json()
    assert len(detail["predictions"]) == 3 and detail["alert"]["risk_level"] == "Élevé"

    again = client.post("/predict", json={"transaction_id": 10}).json()  # deja analysee : pas de doublon
    assert again["already_analyzed"] is True
    assert client.get("/alerts").json()["total"] == 1
    assert len(client.get("/transactions/10").json()["predictions"]) == 3


def test_predict_errors(client):
    assert client.post("/predict", json={"transaction_id": 999}).status_code == 404
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"transaction_id": 1, "transaction": tx(1)}).status_code == 422
    assert client.get("/transactions/999").status_code == 404
    assert client.get("/transactions", params={"level": "Inconnu"}).status_code == 422


def test_predict_on_unscored_type_gives_low_risk_without_alert(client):
    body = client.post("/predict", json={"transaction": tx(20, type_="PAYMENT", dest="M1")}).json()
    assert body["level"] == "Faible" and body["risk_score"] == 0.0 and body["alert_created"] is False
    assert client.get("/alerts").json()["total"] == 0


def test_list_transactions_filters_and_pagination(client):
    client.post("/predict", json={"transaction": tx(30, label=1)})
    client.post("/predict", json={"transaction": tx(31, amount=200000, old_o=900000, new_o=700000, dest="D2")})
    client.post("/predict", json={"transaction": tx(32, type_="CASH_IN", dest="D3")})
    allrows = client.get("/transactions").json()
    assert allrows["total"] == 3 and [i["transaction_id"] for i in allrows["items"]] == [32, 31, 30]
    assert client.get("/transactions", params={"level": "Élevé"}).json()["total"] == 1
    assert client.get("/transactions", params={"min_score": 30}).json()["total"] == 2
    assert len(client.get("/transactions", params={"limit": 1, "offset": 1}).json()["items"]) == 1


def test_metrics_with_labels(client):
    client.post("/predict", json={"transaction": tx(40, label=1)})  # fraude detectee
    client.post("/predict", json={"transaction": tx(41, type_="CASH_IN", dest="D5", label=0)})
    m = client.get("/metrics").json()
    assert m["transactions"] == 2 and m["analyzed"] == 2
    assert m["by_level"] == {"Faible": 1, "Modéré": 0, "Élevé": 1}
    assert m["evaluation_on_labelled"]["recall"] == 1.0 and m["evaluation_on_labelled"]["precision"] == 1.0
    assert m["latency_ms"]["mean"] >= 0 and m["errors"] == 0


def test_api_key_is_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("FRAUDLENS_API_KEY", "secret")
    assert client.get("/health").status_code == 200  # /health reste ouvert
    assert client.post("/transactions", json=tx(50)).status_code == 401
    assert client.post("/transactions", json=tx(50), headers={"X-API-Key": "mauvaise"}).status_code == 401
    assert client.post("/transactions", json=tx(50), headers={"X-API-Key": "secret"}).status_code == 201


def test_predict_returns_503_without_model(engine, monkeypatch):
    from fraudlens.scoring.engine import RiskScorer

    def broken(*args, **kwargs):
        raise FileNotFoundError("modele absent")

    monkeypatch.setattr(RiskScorer, "from_artifacts", classmethod(lambda cls, *a, **k: broken()))
    with TestClient(create_app(engine=engine)) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json={"transaction": tx(60)}).status_code == 503


def test_account_history_features_use_only_the_past(engine):
    session_factory = make_session_factory(engine)
    Base.metadata.create_all(engine)
    scorer = FakeScorer()
    with session_factory() as session:
        results = []
        for tid, step in ((1, 10), (2, 14), (3, 20)):
            t = store_transaction(session, TransactionIn(**tx(tid, dest="D9", step=step)))
            results.append(process_transaction(session, scorer, t))
        f = [r["features"].iloc[0] for r in results]
        assert [int(x["dest_prev_count"]) for x in f] == [0, 1, 2]
        assert [float(x["dest_steps_since_last"]) for x in f] == [-1.0, 4.0, 6.0]
        stat = session.get(AccountStat, "D9")
        assert stat.in_count == 3 and stat.last_in_step == 20
        assert session.scalar(select(func.count()).select_from(Prediction)) == 9
        assert session.scalar(select(func.count()).select_from(Alert)) == 3
'@
[IO.File]::WriteAllText((Join-Path (Get-Location) $p),$c+"`n",$u)
Write-Host 'OK tests/test_api.py'
if(-not (Test-Path src\fraudlens\api\__init__.py)){ New-Item src\fraudlens\api\__init__.py -ItemType File | Out-Null }
if(-not (Test-Path src\fraudlens\streaming\__init__.py)){ New-Item src\fraudlens\streaming\__init__.py -ItemType File | Out-Null }
