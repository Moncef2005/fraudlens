
"""Parametres communs Kafka (cahier des charges, niveau 3)."""
import os

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
TOPIC_TRANSACTIONS = "fraudlens.transactions"   # entree : transactions a analyser
TOPIC_PREDICTIONS = "fraudlens.predictions"     # sortie : un resultat par transaction
TOPIC_ALERTS = "fraudlens.alerts"               # sortie : seulement niveaux Modere et Eleve
