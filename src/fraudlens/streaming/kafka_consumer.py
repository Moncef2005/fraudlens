
"""Consommateur Kafka : lit fraudlens.transactions, appelle l'API (POST /predict), publie les resultats.

  fraudlens.transactions --> [ce programme] --> API /predict --> fraudlens.predictions (tous)
                                                              --> fraudlens.alerts      (Modere et Eleve)

Fiabilite : le message n'est valide (commit) qu'APRES traitement (au moins une livraison). Si un message est
rejoue, /predict reconnait la transaction deja analysee et ne la compte pas deux fois.
Usage :
    python -m fraudlens.streaming.kafka_consumer --max 500 --idle-timeout 15
"""
import argparse
import json
import time
from collections import Counter

import httpx

from fraudlens.streaming.kafka_common import BOOTSTRAP, TOPIC_ALERTS, TOPIC_PREDICTIONS, TOPIC_TRANSACTIONS


def handle_message(value: bytes, http, producer) -> dict | None:
    """Traite un message : API puis publication. Retourne le resultat, ou None en cas d'echec."""
    payload = json.loads(value.decode("utf-8"))
    for attempt in range(3):
        try:
            r = http.post("/predict", json={"transaction": payload})
            if r.status_code == 200:
                result = r.json()
                out = json.dumps(result, default=str).encode("utf-8")
                key = str(payload["transaction_id"])
                producer.produce(TOPIC_PREDICTIONS, key=key, value=out)
                if result.get("level") != "Faible":
                    producer.produce(TOPIC_ALERTS, key=key, value=out)
                producer.poll(0)
                return result
            if r.status_code < 500:   # erreur de donnees : inutile de reessayer
                return None
        except httpx.HTTPError:
            pass
        time.sleep(0.2 * (attempt + 1))
    return None


def run(consumer, producer, http, max_messages: int, idle_timeout: float) -> dict:
    levels, latencies, failed, n = Counter(), [], 0, 0
    last_msg = time.monotonic()
    while n < max_messages:
        msg = consumer.poll(1.0)
        if msg is None:
            if time.monotonic() - last_msg > idle_timeout:
                break
            continue
        if msg.error():
            failed += 1
            continue
        last_msg = time.monotonic()
        t0 = time.perf_counter()
        result = handle_message(msg.value(), http, producer)
        latencies.append((time.perf_counter() - t0) * 1000)
        if result is None:
            failed += 1
        else:
            levels[result.get("level")] += 1
        consumer.commit(message=msg, asynchronous=False)   # valide seulement apres traitement
        n += 1
    producer.flush()
    return {"messages": n, "echecs": failed, "niveaux": dict(levels), "latences_ms": latencies}


def main(argv=None) -> None:
    from confluent_kafka import Consumer, Producer
    import numpy as np

    p = argparse.ArgumentParser(description="Consommateur Kafka -> API FraudLens")
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--max", type=int, default=500)
    p.add_argument("--idle-timeout", type=float, default=15.0, help="arret apres N secondes sans message")
    p.add_argument("--group", default="fraudlens-scorer")
    p.add_argument("--api-key", default=None)
    args = p.parse_args(argv)

    consumer = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": args.group, "auto.offset.reset": "earliest",
                         "enable.auto.commit": False})
    consumer.subscribe([TOPIC_TRANSACTIONS])
    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    with httpx.Client(base_url=args.api, headers=headers, timeout=60.0) as http:
        print(f"Consommateur : {TOPIC_TRANSACTIONS} -> {args.api}/predict (max {args.max}, arret apres {args.idle_timeout:.0f} s d'inactivite)")
        t0 = time.perf_counter()
        res = run(consumer, producer, http, args.max, args.idle_timeout)
        elapsed = time.perf_counter() - t0
    consumer.close()
    lat = np.array(res["latences_ms"]) if res["latences_ms"] else None
    print("\n" + "=" * 70 + "\nRESULTATS DU CONSOMMATEUR KAFKA\n" + "=" * 70)
    print(f"Messages traites : {res['messages']:,} | echecs : {res['echecs']} | duree : {elapsed:.1f} s")
    print(f"Niveaux de risque : {res['niveaux']}")
    if lat is not None:
        print(f"Temps par message (ms) : mediane {np.median(lat):.1f} | p95 {np.percentile(lat, 95):.1f} | max {lat.max():.1f}")
    print(f"Resultats publies dans {TOPIC_PREDICTIONS} et {TOPIC_ALERTS}")


if __name__ == "__main__":
    main()
