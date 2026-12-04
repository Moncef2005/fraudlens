"""Traitement des alertes par un analyste : changer le statut, ajouter une note, consulter l'historique.

Routes :
  GET   /alerts/summary        nombre d'alertes par statut
  GET   /alerts/{alert_id}     une alerte, sa transaction et l'historique de ses changements
  PATCH /alerts/{alert_id}     changer le statut (et/ou ajouter une note) ; chaque changement est conserve
Statuts : open (nouvelle), in_review (en cours), confirmed (fraude confirmee), false_positive (fausse alerte).
"""
import json
from typing import Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from fraudlens.api.auth import analyst_or_open
from fraudlens.api.db import Alert, AlertHistory, Transaction

STATUSES = ("open", "in_review", "confirmed", "false_positive")
AlertStatus = Literal["open", "in_review", "confirmed", "false_positive"]


class AlertUpdate(BaseModel):
    status: AlertStatus
    note: str | None = Field(default=None, max_length=500)
    analyst: str | None = Field(default=None, max_length=64)


def alert_detail(session, alert: Alert) -> dict:
    tx = session.get(Transaction, alert.transaction_id)
    history = session.scalars(
        select(AlertHistory).where(AlertHistory.alert_id == alert.alert_id).order_by(AlertHistory.history_id)
    ).all()
    return {
        "alert_id": alert.alert_id, "transaction_id": alert.transaction_id, "risk_level": alert.risk_level,
        "alert_status": alert.alert_status, "creation_date": alert.creation_date,
        "explanation": json.loads(alert.explanation),
        "transaction": None if tx is None else {
            "type": tx.transaction_type, "amount": tx.amount, "step": tx.step,
            "source_account": tx.source_account, "destination_account": tx.destination_account,
        },
        "history": [
            {"old_status": h.old_status, "new_status": h.new_status, "note": h.note,
             "changed_by": h.changed_by, "changed_at": h.changed_at}
            for h in history
        ],
    }


def register_alert_routes(app, get_session, require_key) -> None:
    @app.get("/alerts/summary", dependencies=[Depends(require_key)])
    def alerts_summary(session=Depends(get_session)):
        rows = dict(session.execute(select(Alert.alert_status, func.count()).group_by(Alert.alert_status)).all())
        return {"total": sum(rows.values()), "by_status": {s: rows.get(s, 0) for s in STATUSES}}

    @app.get("/alerts/{alert_id}", dependencies=[Depends(require_key)])
    def get_alert(alert_id: int, session=Depends(get_session)):
        alert = session.get(Alert, alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"Alerte {alert_id} introuvable.")
        return alert_detail(session, alert)

    @app.patch("/alerts/{alert_id}", dependencies=[Depends(require_key)])
    def update_alert(alert_id: int, body: AlertUpdate, session=Depends(get_session), user=Depends(analyst_or_open)):
        alert = session.get(Alert, alert_id)
        if alert is None:
            raise HTTPException(status_code=404, detail=f"Alerte {alert_id} introuvable.")
        session.add(AlertHistory(alert_id=alert_id, old_status=alert.alert_status, new_status=body.status,
                                 note=body.note, changed_by=user["username"] if user else body.analyst))
        alert.alert_status = body.status
        session.commit()
        return alert_detail(session, alert)
