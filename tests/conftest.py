"""Isolation des tests : les variables d'environnement de la plateforme (connexion exigee, cle d'API, Redis...)
ne doivent pas changer le resultat des tests, meme si elles sont definies dans le terminal."""
import pytest

PLATFORM_VARS = (
    "FRAUDLENS_AUTH", "FRAUDLENS_API_KEY", "FRAUDLENS_JWT_SECRET", "FRAUDLENS_ADMIN_USER",
    "FRAUDLENS_ADMIN_PASSWORD", "FRAUDLENS_API_URL", "REDIS_URL", "MLFLOW_TRACKING_URI", "KAFKA_BOOTSTRAP",
)


@pytest.fixture(autouse=True)
def _clean_platform_environment(monkeypatch):
    for name in PLATFORM_VARS:
        monkeypatch.delenv(name, raising=False)