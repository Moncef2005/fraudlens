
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
