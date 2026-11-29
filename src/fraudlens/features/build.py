"""Feature engineering de PaySim, sans fuite de donnees.

Principe : chaque variable d'une transaction n'utilise que
  - l'information de cette transaction,
  - l'historique des transactions PRECEDENTES.
Aucune information future et aucune etiquette (isFraud) n'entre dans les variables.

Usage :
    python -m fraudlens.features.build
"""
import json

import numpy as np
import pandas as pd

from fraudlens.core.config import PROCESSED_DIR, REPORTS_DIR
from fraudlens.data.prepare import TEST_PATH, TRAIN_PATH, VAL_PATH

TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

BASE_COLUMNS = [
    "tx_id",
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]

# Colonnes conservees pour l'identification et l'evaluation, JAMAIS utilisees comme variables.
ID_COLUMNS = ["tx_id", "step", "isFraud"]

# nom de la variable : (groupe, description)
FEATURE_DOC = {
    "amount": ("Montants et soldes", "Montant de la transaction"),
    "oldbalanceOrg": ("Montants et soldes", "Solde de l'émetteur avant la transaction"),
    "newbalanceOrig": ("Montants et soldes", "Solde de l'émetteur après la transaction"),
    "oldbalanceDest": ("Montants et soldes", "Solde du destinataire avant la transaction"),
    "newbalanceDest": ("Montants et soldes", "Solde du destinataire après la transaction"),
    "type_CASH_IN": ("Type (encodage one-hot)", "1 si la transaction est de type CASH_IN"),
    "type_CASH_OUT": ("Type (encodage one-hot)", "1 si la transaction est de type CASH_OUT"),
    "type_DEBIT": ("Type (encodage one-hot)", "1 si la transaction est de type DEBIT"),
    "type_PAYMENT": ("Type (encodage one-hot)", "1 si la transaction est de type PAYMENT"),
    "type_TRANSFER": ("Type (encodage one-hot)", "1 si la transaction est de type TRANSFER"),
    "err_orig": (
        "Cohérence des soldes",
        "newbalanceOrig + amount - oldbalanceOrg : vaut 0 si l'émetteur est débité exactement du montant "
        "(valable pour TRANSFER et CASH_OUT, les seuls types où la fraude existe)",
    ),
    "err_dest": (
        "Cohérence des soldes",
        "oldbalanceDest + amount - newbalanceDest : vaut 0 si le destinataire est crédité exactement du montant "
        "(valable pour TRANSFER et CASH_OUT)",
    ),
    "orig_emptied": ("Indicateurs de comportement", "1 si le compte émetteur est vidé (solde final nul, solde initial positif)"),
    "amount_equals_orig_balance": ("Indicateurs de comportement", "1 si le montant égale tout le solde initial de l'émetteur"),
    "orig_balance_zero": ("Indicateurs de comportement", "1 si le solde initial de l'émetteur est nul"),
    "dest_zero_before": ("Indicateurs de comportement", "1 si le solde initial du destinataire est nul"),
    "dest_unchanged": ("Indicateurs de comportement", "1 si le solde du destinataire ne change pas"),
    "amount_is_zero": ("Indicateurs de comportement", "1 si le montant est nul"),
    "amount_to_orig_balance": (
        "Ratios",
        "Montant / solde initial de l'émetteur (0 si le solde initial est nul, plafonné à 10)",
    ),
    "log_amount": ("Transformations logarithmiques", "log(1 + montant)"),
    "log_oldbalanceOrg": ("Transformations logarithmiques", "log(1 + solde initial de l'émetteur)"),
    "log_newbalanceOrig": ("Transformations logarithmiques", "log(1 + solde final de l'émetteur)"),
    "log_oldbalanceDest": ("Transformations logarithmiques", "log(1 + solde initial du destinataire)"),
    "log_newbalanceDest": ("Transformations logarithmiques", "log(1 + solde final du destinataire)"),
    "hour_of_day": ("Temps", "Heure de la journée (step modulo 24). Le step brut n'est pas utilisé : il dérive dans le temps."),
    "orig_prev_count": ("Historique du compte (passé uniquement)", "Nombre de transactions précédentes du compte émetteur"),
    "dest_prev_count": ("Historique du compte (passé uniquement)", "Nombre de transactions précédentes reçues par le compte destinataire"),
    "dest_steps_since_last": (
        "Historique du compte (passé uniquement)",
        "Heures écoulées depuis la dernière transaction reçue par le destinataire (-1 si aucune)",
    ),
}
FEATURE_COLUMNS = list(FEATURE_DOC)

FORBIDDEN_AS_FEATURE = {"isFraud", "isFlaggedFraud", "tx_id", "step"}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construit les variables a partir de transactions triees par ordre chronologique."""
    if FORBIDDEN_AS_FEATURE & set(FEATURE_COLUMNS):
        raise RuntimeError("Une colonne interdite est declaree comme variable.")

    df = df.reset_index(drop=True)
    step = df["step"].to_numpy(dtype="int32")
    if len(step) > 1 and (np.diff(step) < 0).any():
        raise ValueError("Les transactions doivent etre triees par step (ordre chronologique).")

    amount = df["amount"].to_numpy(dtype="float64")
    old_o = df["oldbalanceOrg"].to_numpy(dtype="float64")
    new_o = df["newbalanceOrig"].to_numpy(dtype="float64")
    old_d = df["oldbalanceDest"].to_numpy(dtype="float64")
    new_d = df["newbalanceDest"].to_numpy(dtype="float64")
    f32 = np.float32

    cols = {
        "tx_id": df["tx_id"].to_numpy(dtype="int64"),
        "step": step.astype("int16"),
        "isFraud": df["isFraud"].to_numpy(dtype="int8"),
    }

    # Montants et soldes
    cols["amount"] = amount.astype(f32)
    cols["oldbalanceOrg"] = old_o.astype(f32)
    cols["newbalanceOrig"] = new_o.astype(f32)
    cols["oldbalanceDest"] = old_d.astype(f32)
    cols["newbalanceDest"] = new_d.astype(f32)

    # Type : encodage one-hot avec une liste fixe (memes colonnes dans train, validation et test)
    type_str = df["type"].astype(str).to_numpy()
    for t in TYPES:
        cols[f"type_{t}"] = (type_str == t).astype("int8")

    # Coherence des soldes (calculee en float64 avant conversion)
    cols["err_orig"] = (new_o + amount - old_o).astype(f32)
    cols["err_dest"] = (old_d + amount - new_d).astype(f32)

    # Indicateurs de comportement
    cols["orig_emptied"] = ((new_o == 0) & (old_o > 0)).astype("int8")
    cols["amount_equals_orig_balance"] = ((amount == old_o) & (old_o > 0)).astype("int8")
    cols["orig_balance_zero"] = (old_o == 0).astype("int8")
    cols["dest_zero_before"] = (old_d == 0).astype("int8")
    cols["dest_unchanged"] = (old_d == new_d).astype("int8")
    cols["amount_is_zero"] = (amount == 0).astype("int8")

    # Ratio montant / solde initial, plafonne a 10
    ratio = np.where(old_o > 0, amount / np.where(old_o > 0, old_o, 1.0), 0.0)
    cols["amount_to_orig_balance"] = np.minimum(ratio, 10.0).astype(f32)

    # Transformations logarithmiques
    cols["log_amount"] = np.log1p(amount).astype(f32)
    cols["log_oldbalanceOrg"] = np.log1p(old_o).astype(f32)
    cols["log_newbalanceOrig"] = np.log1p(new_o).astype(f32)
    cols["log_oldbalanceDest"] = np.log1p(old_d).astype(f32)
    cols["log_newbalanceDest"] = np.log1p(new_d).astype(f32)

    # Temps
    cols["hour_of_day"] = (step % 24).astype("int8")

    # Historique des comptes : uniquement les transactions PRECEDENTES (ordre chronologique)
    orig_codes = pd.factorize(df["nameOrig"])[0]
    dest_codes = pd.factorize(df["nameDest"])[0]
    cols["orig_prev_count"] = pd.Series(orig_codes).groupby(orig_codes).cumcount().to_numpy(dtype="int32")
    cols["dest_prev_count"] = pd.Series(dest_codes).groupby(dest_codes).cumcount().to_numpy(dtype="int32")

    step_s = pd.Series(step.astype("float64"))
    last_step = step_s.groupby(dest_codes).shift(1)
    cols["dest_steps_since_last"] = (step_s - last_step).fillna(-1).to_numpy(dtype=f32)

    return pd.DataFrame(cols)[ID_COLUMNS + FEATURE_COLUMNS]


def load_splits() -> tuple[pd.DataFrame, list[int]]:
    paths = (TRAIN_PATH, VAL_PATH, TEST_PATH)
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"{p} introuvable. Lance d'abord : python -m fraudlens.data.prepare")
    parts = [pd.read_parquet(p, columns=BASE_COLUMNS) for p in paths]
    sizes = [len(x) for x in parts]
    full = pd.concat(parts, ignore_index=True)
    return full, sizes


def print_summary(train_feats: pd.DataFrame) -> None:
    risk = train_feats[(train_feats["type_TRANSFER"] == 1) | (train_feats["type_CASH_OUT"] == 1)]
    checks = {
        "Compte emetteur vide": risk["orig_emptied"] == 1,
        "Solde destinataire nul avant": risk["dest_zero_before"] == 1,
        "Solde destinataire inchange apres": risk["dest_unchanged"] == 1,
        "Montant = tout le solde emetteur": risk["amount_equals_orig_balance"] == 1,
        "Montant nul": risk["amount_is_zero"] == 1,
        "err_orig = 0 (coherent)": risk["err_orig"].abs() < 0.01,
        "err_dest = 0 (coherent)": risk["err_dest"].abs() < 0.01,
        "Destinataire deja connu (historique > 0)": risk["dest_prev_count"] > 0,
    }
    table = pd.DataFrame({name: mask.groupby(risk["isFraud"]).mean() * 100 for name, mask in checks.items()}).T
    table = table.reindex(columns=[0, 1])
    table.columns = ["Normales (%)", "Fraudes (%)"]
    print("\nVariables cles par classe (train, TRANSFER et CASH_OUT) :")
    print(table.round(2).to_string())


def write_feature_doc() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_features": len(FEATURE_COLUMNS),
        "target": "isFraud",
        "id_columns_not_features": ID_COLUMNS,
        "features": {name: {"groupe": g, "description": d} for name, (g, d) in FEATURE_DOC.items()},
    }
    out = REPORTS_DIR / "feature_columns.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Documentation des variables : {out}")


def main() -> None:
    full, sizes = load_splits()
    print(f"Transactions chargees : {len(full):,} (train {sizes[0]:,} | validation {sizes[1]:,} | test {sizes[2]:,})")

    feats = build_features(full)
    del full

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    start = 0
    train_feats = None
    for name, n in zip(("train", "val", "test"), sizes):
        part = feats.iloc[start : start + n]
        start += n
        path = PROCESSED_DIR / f"features_{name}.parquet"
        part.to_parquet(path, index=False)
        fraud = int(part["isFraud"].sum())
        print(f"  {name:<6} {len(part):>9,} lignes | {len(FEATURE_COLUMNS)} variables | fraudes : {fraud:,} -> {path.name}")
        if name == "train":
            train_feats = part

    print_summary(train_feats)
    write_feature_doc()


if __name__ == "__main__":
    main()
