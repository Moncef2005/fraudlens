
"""Producteur Kafka : publie les transactions du jeu de test dans le topic fraudlens.transactions.

La cle du message est le compte emetteur : toutes les transactions d'un meme compte vont dans la meme partition,
donc sont lues dans l'ordre (indispensable pour l'historique des comptes).

Usage :
    python -m fraudlens.streaming.kafka_producer --limit 500 --preload-history
Option --preload-history : charge dans PostgreSQL l'historique de depart des comptes (comme le simulateur), pour que
les variables d'historique soient correctes. A faire une fois, sur une base vide (utilise DATABASE_URL).
"""
import argparse
import json
import time

from fraudlens.streaming.kafka_common import BOOTSTRAP, TOPIC_TRANSACTIONS


def event_to_message(event) -> tuple[str, bytes]:
    """(cle, valeur) du message Kafka pour une transaction (objet TransactionIn)."""
    payload = event.model_dump(exclude_none=False)
    return event.source_account, json.dumps(payload).encode("utf-8")


def publish(producer, events, rate: float = 0.0, topic: str = TOPIC_TRANSACTIONS) -> int:
    n = 0
    for event in events:
        t0 = time.perf_counter()
        key, value = event_to_message(event)
        producer.produce(topic, key=key, value=value)
        producer.poll(0)
        n += 1
        if rate > 0:
            time.sleep(max(0.0, 1.0 / rate - (time.perf_counter() - t0)))
    producer.flush()
    return n


def main(argv=None) -> None:
    from confluent_kafka import Producer
    from sqlalchemy import func, select

    from fraudlens.api.db import AccountStat, Base, make_engine, make_session_factory
    from fraudlens.streaming.simulator import build_history, load_stream, to_event

    p = argparse.ArgumentParser(description="Producteur Kafka de transactions")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--rate", type=float, default=0.0, help="messages par seconde (0 = le plus vite possible)")
    p.add_argument("--preload-history", action="store_true")
    args = p.parse_args(argv)

    stream = load_stream(args.limit)
    if args.preload_history:
        engine = make_engine()
        Base.metadata.create_all(engine)
        with make_session_factory(engine)() as session:
            if session.scalar(select(func.count()).select_from(AccountStat)):
                print("Historique des comptes deja present : chargement ignore.")
            else:
                history = build_history(set(stream["nameOrig"]) | set(stream["nameDest"]))
                session.bulk_insert_mappings(AccountStat, history)
                session.commit()
                print(f"Historique de depart charge : {len(history):,} comptes")
    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    n = publish(producer, (to_event(r) for r in stream.itertuples(index=False)), rate=args.rate)
    print(f"{n:,} transactions publiees dans {TOPIC_TRANSACTIONS} ({BOOTSTRAP})")


if __name__ == "__main__":
    main()
