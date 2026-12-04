"""Onglets supplementaires du tableau de bord : Graphe, Score combine, Temps reel (API).

Chaque onglet est une fonction qui s'affiche avec Streamlit ; la lecture de l'API est separee (fetch_api) pour etre testee.
"""
from __future__ import annotations

import json
import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import average_precision_score

from fraudlens.core.config import FIGURES_DIR, REPORTS_DIR
from fraudlens.dashboard.logic import LEVELS, risk_only

LEVEL_COLORS = {"Faible": "#54A24B", "Modéré": "#F2A541", "Élevé": "#E45756"}
GRAPH_FIGURES = [
    ("15_degree_distribution.png", "Distribution des degrés (nombre de liens par compte)"),
    ("16_components.png", "Composantes connexes (groupes de comptes reliés)"),
    ("17_node_indicators.png", "Indicateurs des comptes (centralité, communautés)"),
    ("18_graph_examples.png", "Exemples de sous-graphes autour de comptes frauduleux"),
    ("19_graph_models_pr_curves.png", "Modèles de graphe contre modèles tabulaires (courbes précision-rappel)"),
]


def _chart(fig) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ graphe
def render_graph_tab(reports_dir=REPORTS_DIR, figures_dir=FIGURES_DIR) -> None:
    st.subheader("Graphe des transactions")
    st.caption("Les comptes sont les nœuds, chaque transaction est un lien. Résultats de l'analyse de graphe (étape 7) "
               "et des modèles de graphe (étape 7b, agrégation des voisins à 1 saut).")
    summary_path = reports_dir / "graph_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        flat = {k: v for k, v in summary.items() if isinstance(v, (int, float, str))}
        cols = st.columns(min(4, max(1, len(flat))))
        for i, (k, v) in enumerate(list(flat.items())[:8]):
            cols[i % len(cols)].metric(k.replace("_", " "), f"{v:,.4g}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else v)
    else:
        st.info("Résumé du graphe introuvable. Lance : python -m fraudlens.graph.analyze")
    comp_path = reports_dir / "graph_models_comparison.csv"
    if comp_path.exists():
        st.markdown("**Modèles de graphe contre modèles tabulaires**")
        st.dataframe(pd.read_csv(comp_path).round(4), hide_index=True)
    ind_path = reports_dir / "graph_node_indicators.csv"
    if ind_path.exists():
        st.markdown("**Indicateurs de comptes (échantillon)**")
        st.dataframe(pd.read_csv(ind_path).head(50).round(4), hide_index=True)
    shown = False
    for name, caption in GRAPH_FIGURES:
        path = figures_dir / name
        if path.exists():
            st.image(str(path), caption=caption)
            shown = True
    if not shown:
        st.info("Aucune figure de graphe trouvée dans reports/figures.")


# ------------------------------------------------------------------ score combine
def render_combined_tab(df: pd.DataFrame) -> None:
    st.subheader("Score de risque combiné (0 à 100)")
    st.caption("Combine le modèle supervisé, trois détecteurs d'anomalies et des signaux de comportement (étape 10). "
               "C'est le même score que celui renvoyé par l'API. Un score élevé n'est pas une preuve de fraude.")
    if "risk_score" not in df.columns or "risk_level" not in df.columns:
        st.info("Score combiné absent des données du tableau de bord. Relance : python -m fraudlens.dashboard.prepare_data")
        return
    risky = risk_only(df)
    counts = df["risk_level"].value_counts().reindex(LEVELS, fill_value=0)
    c1, c2, c3 = st.columns(3)
    for col, level in zip((c1, c2, c3), LEVELS):
        col.metric(f"Niveau {level}", f"{int(counts[level]):,}".replace(",", " "))
    fraud = risky["isFraud"].to_numpy() == 1
    high = (risky["risk_level"] == "Élevé").to_numpy()
    tp, fp, fn = int((high & fraud).sum()), int((high & ~fraud).sum()), int((~high & fraud).sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Précision (niveau élevé)", f"{tp / (tp + fp):.1%}" if tp + fp else "n/a")
    m2.metric("Rappel (niveau élevé)", f"{tp / (tp + fn):.1%}" if tp + fn else "n/a")
    m3.metric("Fausses alertes", f"{fp:,}".replace(",", " "))
    m4.metric("Fraudes manquées", f"{fn:,}".replace(",", " "))
    if fraud.any() and (~fraud).any():
        st.markdown("**PR-AUC sur les transactions notées (TRANSFER et CASH_OUT)**")
        st.dataframe(pd.DataFrame([
            {"Score": "Score combiné (0-100)", "PR-AUC": average_precision_score(fraud, risky["risk_score"])},
            {"Score": "Modèle supervisé seul", "PR-AUC": average_precision_score(fraud, risky["score_supervised"])},
        ]).round(4), hide_index=True)
    fig = px.histogram(risky, x="risk_score", color="risk_level", color_discrete_map=LEVEL_COLORS, nbins=50, log_y=True,
                       category_orders={"risk_level": LEVELS}, title="Distribution du score de risque (échelle logarithmique)")
    _chart(fig)


# ------------------------------------------------------------------ temps reel (API)
def _headers(api_key: str | None, token: str | None) -> dict:
    headers = {}
    if api_key:
        headers["X-API-Key"] = api_key
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def login_api(base_url: str, username: str, password: str, post=httpx.post) -> dict:
    """Connexion d'un analyste (POST /auth/login). Renvoie {'access_token', 'username', 'role', ...} ou {'error': ...}."""
    try:
        r = post(f"{base_url.rstrip('/')}/auth/login", json={"username": username, "password": password}, timeout=5.0)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"API injoignable ({type(exc).__name__})."}
    if r.status_code == 200:
        return r.json()
    if r.status_code == 429:
        return {"error": "Trop d'essais : réessaie dans quelques minutes."}
    return {"error": "Identifiants invalides." if r.status_code == 401 else f"Refus de l'API (HTTP {r.status_code})."}


def fetch_api(base_url: str, api_key: str | None = None, get=httpx.get, token: str | None = None) -> dict:
    """Lit l'API (sante, indicateurs, dernieres alertes). Renvoie {'error': ...} si l'API est injoignable."""
    headers = _headers(api_key, token)
    try:
        base = base_url.rstrip("/")
        health = get(f"{base}/health", headers=headers, timeout=3.0).json()
        metrics = get(f"{base}/metrics", headers=headers, timeout=5.0)
        alerts = get(f"{base}/alerts", headers=headers, params={"limit": 50}, timeout=5.0)
        if metrics.status_code != 200 or alerts.status_code != 200:
            return {"error": f"API joignable mais refus (HTTP {metrics.status_code}/{alerts.status_code}) : connecte-toi ou fournis la clé d'API."}
        return {"health": health, "metrics": metrics.json(), "alerts": alerts.json()}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"API injoignable ({type(exc).__name__}). Lance : uvicorn fraudlens.api.main:app --port 8000"}


STATUS_LABELS = {"open": "Nouvelle", "in_review": "En cours", "confirmed": "Fraude confirmée", "false_positive": "Fausse alerte"}


def update_alert(base_url: str, api_key: str | None, alert_id: int, status: str, note: str | None = None,
                 analyst: str | None = None, patch=httpx.patch, token: str | None = None) -> dict:
    """Change le statut d'une alerte via l'API (PATCH /alerts/{id}). Renvoie l'alerte mise a jour ou {'error': ...}."""
    headers = _headers(api_key, token)
    body = {"status": status, "note": note or None, "analyst": analyst or None}
    try:
        r = patch(f"{base_url.rstrip('/')}/alerts/{alert_id}", json=body, headers=headers, timeout=5.0)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"API injoignable ({type(exc).__name__})."}
    if r.status_code != 200:
        return {"error": f"Refus de l'API (HTTP {r.status_code}) : {r.text[:200]}"}
    return r.json()


def render_live_tab() -> None:
    st.subheader("Temps réel : alertes et indicateurs de l'API")
    st.caption("Cet onglet lit l'API en direct (alertes enregistrées par le simulateur ou le consommateur Kafka) "
               "et permet à l'analyste de traiter les alertes.")
    url = st.text_input("Adresse de l'API", value=os.getenv("FRAUDLENS_API_URL", "http://127.0.0.1:8000"), key="live_api_url")
    key = st.text_input("Clé d'API (si l'API en exige une)", value="", type="password", key="live_api_key")
    token = st.session_state.get("live_token")
    if token:
        who = st.session_state.get("live_user", {})
        st.success(f"Connecté : {who.get('username')} ({who.get('role')})")
        if st.button("Se déconnecter", key="live_logout"):
            for k in ("live_token", "live_user", "live_data"):
                st.session_state.pop(k, None)
            st.rerun()
    else:
        with st.expander("Connexion analyste (si l'API exige une connexion)"):
            lu = st.text_input("Nom d'utilisateur", key="live_login_user")
            lp = st.text_input("Mot de passe", type="password", key="live_login_pass")
            if st.button("Se connecter", key="live_login_btn"):
                res = login_api(url, lu, lp)
                if "error" in res:
                    st.error(res["error"])
                else:
                    st.session_state["live_token"] = res["access_token"]
                    st.session_state["live_user"] = {"username": res["username"], "role": res["role"]}
                    st.rerun()
    if st.button("Actualiser", key="live_refresh"):
        st.session_state["live_data"] = fetch_api(url, key or None, token=token)
    data = st.session_state.get("live_data")
    if data is None:
        st.info("Clique sur « Actualiser » pour lire l'API.")
        return
    if "error" in data:
        st.error(data["error"])
        return
    h, m, a = data["health"], data["metrics"], data["alerts"]
    st.success(f"API : {h.get('status')} | base : {h.get('database')} | modèle : {h.get('model')}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{m.get('transactions', 0):,}".replace(",", " "))
    c2.metric("Analysées", f"{m.get('analyzed', 0):,}".replace(",", " "))
    c3.metric("Erreurs", m.get("errors", 0))
    lat = m.get("latency_ms") or {}
    c4.metric("Latence p95 (ms)", f"{lat.get('p95', 0):.0f}" if lat else "n/a")
    by_level = m.get("by_level") or {}
    if by_level:
        _chart(px.bar(pd.DataFrame({"niveau": list(by_level), "transactions": list(by_level.values())}), x="niveau", y="transactions",
                      color="niveau", color_discrete_map=LEVEL_COLORS, title="Niveaux de risque (enregistrés par l'API)"))
    ev = m.get("evaluation_on_labelled")
    if ev:
        st.markdown("**Évaluation sur les transactions étiquetées**")
        st.dataframe(pd.DataFrame([ev]).round(4), hide_index=True)

    items = a.get("items", [])
    st.markdown(f"**Dernières alertes** ({a.get('total', 0)} au total)")
    if not items:
        st.info("Aucune alerte enregistrée.")
        return
    table = pd.DataFrame([{**{k: i[k] for k in ("alert_id", "transaction_id", "risk_level", "type", "amount", "step")},
                           "statut": STATUS_LABELS.get(i.get("alert_status"), i.get("alert_status"))} for i in items])
    st.dataframe(table, hide_index=True)

    st.markdown("**Traiter une alerte**")
    with st.form("alert_form", clear_on_submit=False):
        alert_id = st.selectbox("Alerte", [i["alert_id"] for i in items], key="alert_pick")
        status = st.selectbox("Nouveau statut", list(STATUS_LABELS), format_func=STATUS_LABELS.get, key="alert_status_pick")
        if token:
            analyst = None
            st.caption(f"Analyste : {st.session_state.get('live_user', {}).get('username')} (identité prise du compte connecté)")
        else:
            analyst = st.text_input("Analyste (nom)", key="alert_analyst")
        note = st.text_area("Note (500 caractères maximum)", max_chars=500, key="alert_note")
        submitted = st.form_submit_button("Enregistrer")
    if submitted:
        res = update_alert(url, key or None, int(alert_id), status, note, analyst, token=token)
        if "error" in res:
            st.error(res["error"])
        else:
            st.success(f"Alerte {alert_id} : statut « {STATUS_LABELS[res['alert_status']]} » enregistré ({len(res['history'])} changement(s)).")
            st.session_state["live_data"] = fetch_api(url, key or None, token=token)
