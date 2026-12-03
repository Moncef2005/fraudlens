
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
