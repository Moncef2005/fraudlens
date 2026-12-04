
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


class AlertHistory(Base):
    """Historique des changements de statut d'une alerte (table auxiliaire : qui, quand, quelle note)."""
    __tablename__ = "alert_history"

    history_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[int] = mapped_column(Integer, ForeignKey("alerts.alert_id"), index=True)
    old_status: Mapped[str] = mapped_column(String(16))
    new_status: Mapped[str] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    changed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class User(Base):
    """Utilisateur de la plateforme (analyste ou administrateur). Le mot de passe n'est jamais stocke en clair."""
    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(16), default="analyst")
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
