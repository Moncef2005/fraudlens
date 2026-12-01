"""Test de fumee : l'application Streamlit s'execute sans erreur (si les donnees du tableau de bord existent)."""
import pytest

from fraudlens.core.config import PROCESSED_DIR, ROOT_DIR

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

DATA = PROCESSED_DIR / "dashboard_scored.parquet"


@pytest.mark.skipif(not DATA.exists(), reason="Lance d'abord : python -m fraudlens.dashboard.prepare_data")
def test_app_runs_without_exception():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "dashboard" / "app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 5
