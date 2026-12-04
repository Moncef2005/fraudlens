"""Tableau de bord FraudLens AI (Streamlit).

Lancement :
    streamlit run dashboard/app.py

Les transactions affichees proviennent des jeux de VALIDATION et de TEST : le modele ne les a pas vues
pendant son entrainement. Les etiquettes (fraude reelle) ne servent qu'a evaluer.
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudlens.core.config import PROCESSED_DIR, REPORTS_DIR, ROOT_DIR
from fraudlens.dashboard.extra_tabs import render_combined_tab, render_graph_tab, render_live_tab
from fraudlens.dashboard.logic import LEVELS, assign_risk_level, performance_by_window, risk_only
from fraudlens.explain.shap_utils import compute_shap_values, top_contributions
from fraudlens.features.build import FEATURE_COLUMNS, FEATURE_DOC
from fraudlens.models.metrics import compute_metrics

DATA_PATH = PROCESSED_DIR / "dashboard_scored.parquet"
META_PATH = REPORTS_DIR / "dashboard_meta.json"
MODEL_PATH = ROOT_DIR / "models_store" / "best_model.joblib"
COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
LEVEL_COLORS = {"Faible": "#54A24B", "Modéré": "#F2A541", "Élevé": "#E45756"}
ANOMALY_LABELS = {"anom_iforest": "Isolation Forest", "anom_lof": "Local Outlier Factor", "anom_ae": "Autoencodeur"}

st.set_page_config(page_title="FraudLens AI", layout="wide")


def show_chart(fig) -> None:
    """Affiche un graphique Plotly (compatible avec les anciennes et les nouvelles versions de Streamlit)."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


@st.cache_data(show_spinner="Chargement des transactions...")
def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA_PATH)


@st.cache_data
def load_meta() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not DATA_PATH.exists() or not META_PATH.exists():
    st.error("Donnees du tableau de bord introuvables. Lance d'abord : python -m fraudlens.dashboard.prepare_data")
    st.stop()

data = load_data()
meta = load_meta()

# ------------------------------------------------------------------ barre laterale
st.sidebar.title("FraudLens AI")
st.sidebar.caption("Aide à l'analyse de transactions suspectes. Un score élevé n'est pas une preuve de fraude.")
choice = st.sidebar.radio("Jeu de données", ["Validation + test", "Validation", "Test"])
df = data if choice == "Validation + test" else data[data["split"] == ("val" if choice == "Validation" else "test")]
df = df.copy()

st.sidebar.markdown("**Seuils de risque** (score du modèle supervisé)")
thr_high = st.sidebar.number_input(
    "Seuil « risque élevé »", min_value=0.0, max_value=1.0, value=float(meta["threshold_high"]), step=0.01, format="%.4f"
)
thr_mod = st.sidebar.number_input(
    "Seuil « risque modéré »",
    min_value=0.0,
    max_value=1.0,
    value=min(float(meta["threshold_moderate"]), float(thr_high)),
    step=0.01,
    format="%.4f",
)
st.sidebar.caption(
    f"Valeurs par défaut : élevé = seuil du modèle (meilleur F1 en validation) ; modéré = {meta['moderate_rule']}."
)
st.sidebar.caption(f"Modèle : {meta['model']} | périmètre : {meta['scope']}")

df["niveau"] = assign_risk_level(df["score_supervised"].to_numpy(), thr_high, min(thr_mod, thr_high))
df["heure"] = df["step"]
risk_df = risk_only(df)

st.title("Détection de fraude financière - tableau de bord")
st.caption(
    f"Transactions de {choice.lower()} (steps {int(df['step'].min())} à {int(df['step'].max())}), jamais vues par le modèle "
    "pendant son entraînement. Types CASH_IN, DEBIT et PAYMENT : aucune fraude observée, score nul."
)

tab_overview, tab_explorer, tab_analysis, tab_perf, tab_graph, tab_combined, tab_live = st.tabs(
    ["Vue d'ensemble", "Explorateur", "Analyse d'une transaction", "Performance des modèles", "Graphe", "Score combin\u00e9", "Temps r\u00e9el (API)"]
)

# ------------------------------------------------------------------ vue d'ensemble
with tab_overview:
    n = len(df)
    flagged = df["niveau"] == "Élevé"
    n_fraud = int((df["isFraud"] == 1).sum())
    n_found = int((flagged & (df["isFraud"] == 1)).sum())
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions analysées", f"{n:,}".replace(",", " "))
    c2.metric("Signalées (risque élevé)", f"{int(flagged.sum()):,}".replace(",", " "))
    c3.metric("Part signalée", f"{flagged.mean():.2%}")
    c4.metric("Fraudes réelles (étiquettes)", f"{n_fraud:,}".replace(",", " "))
    c5.metric("Fraudes parmi les signalées", f"{n_found:,}".replace(",", " "))

    left, right = st.columns(2)
    counts = df["niveau"].value_counts().reindex(LEVELS, fill_value=0).rename_axis("niveau").reset_index(name="transactions")
    fig = px.bar(counts, x="niveau", y="transactions", color="niveau", color_discrete_map=LEVEL_COLORS, log_y=True,
                 title="Répartition des niveaux de risque (échelle logarithmique)")
    fig.update_layout(showlegend=False)
    with left:
        show_chart(fig)
    by_type = df.groupby("type").agg(transactions=("tx_id", "count"), signalees=("niveau", lambda s: int((s == "Élevé").sum())),
                                     fraudes=("isFraud", "sum")).reset_index()
    with right:
        st.markdown("**Par type de transaction**")
        st.dataframe(by_type, hide_index=True)

    per_step = df.groupby("step").agg(transactions=("tx_id", "count"), signalees=("niveau", lambda s: int((s == "Élevé").sum()))).reset_index()
    a, b = st.columns(2)
    with a:
        show_chart(px.line(per_step, x="step", y="transactions", title="Transactions par heure (step)"))
    with b:
        show_chart(px.line(per_step, x="step", y="signalees", title="Transactions signalées par heure (step)"))

# ------------------------------------------------------------------ explorateur
with tab_explorer:
    st.subheader("Explorateur de transactions")
    f1, f2, f3 = st.columns(3)
    tx_query = f1.text_input("Identifiant (tx_id)")
    types = sorted(df["type"].unique())
    sel_types = f2.multiselect("Types", types, default=types)
    sel_levels = f3.multiselect("Niveaux de risque", LEVELS, default=LEVELS)
    g1, g2, g3 = st.columns(3)
    amount_min = g1.number_input("Montant minimum", min_value=0.0, value=0.0)
    amount_max = g2.number_input("Montant maximum", min_value=0.0, value=float(df["amount"].max()))
    score_min = g3.number_input("Score minimum", min_value=0.0, max_value=1.0, value=0.0, step=0.01, format="%.4f")
    step_lo, step_hi = st.slider("Période (steps)", int(df["step"].min()), int(df["step"].max()),
                                 (int(df["step"].min()), int(df["step"].max())))

    view = df[df["type"].isin(sel_types) & df["niveau"].isin(sel_levels) & df["amount"].between(amount_min, amount_max)
              & (df["score_supervised"] >= score_min) & df["step"].between(step_lo, step_hi)]
    if tx_query.strip():
        view = view[view["tx_id"].astype(str) == tx_query.strip()]
    st.write(f"**{len(view):,}** transactions correspondent aux filtres (affichage des 1 000 plus risquées).".replace(",", " "))
    shown = view.sort_values("score_supervised", ascending=False).head(1000)[
        ["tx_id", "step", "type", "amount", "nameOrig", "nameDest", "score_supervised", "niveau", "anom_max", "isFraud"]
    ].rename(columns={"score_supervised": "score modèle", "anom_max": "score anomalie max", "isFraud": "fraude réelle"})
    st.dataframe(shown, hide_index=True)

# ------------------------------------------------------------------ analyse d'une transaction
with tab_analysis:
    st.subheader("Analyse d'une transaction")
    default_id = str(int(df.sort_values("score_supervised", ascending=False).iloc[0]["tx_id"]))
    tx_input = st.text_input("Identifiant de la transaction (tx_id)", value=default_id, key="analysis_tx")
    row = df[df["tx_id"].astype(str) == tx_input.strip()]
    if row.empty:
        st.warning("Aucune transaction avec cet identifiant dans le jeu de données sélectionné.")
    else:
        r = row.iloc[0]
        st.markdown(
            f"**Transaction {int(r['tx_id'])}** - type **{r['type']}** - step {int(r['step'])} - montant **{r['amount']:,.2f}** - "
            f"{r['nameOrig']} vers {r['nameDest']}".replace(",", " ")
        )
        st.markdown(f"Niveau de risque : **{r['niveau']}** | fraude réelle (étiquette) : **{'oui' if r['isFraud'] == 1 else 'non'}**")

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Score du modèle supervisé", f"{r['score_supervised']:.4f}")
        s2.metric("Isolation Forest", f"{r['anom_iforest']:.3f}")
        s3.metric("Local Outlier Factor", f"{r['anom_lof']:.3f}")
        s4.metric("Autoencodeur", f"{r['anom_ae']:.3f}")
        st.caption("Scores d'anomalie : rang percentile par rapport à la validation (0,99 = plus inhabituel que 99 % des transactions).")

        st.markdown("**Informations comportementales**")
        flags = {
            "Compte émetteur vidé": r["orig_emptied"], "Montant égal à tout le solde": r["amount_equals_orig_balance"],
            "Solde destinataire nul avant": r["dest_zero_before"], "Solde destinataire inchangé": r["dest_unchanged"],
            "Transactions précédentes du destinataire": r["dest_prev_count"],
            "Heures depuis sa dernière transaction reçue": r["dest_steps_since_last"],
        }
        st.dataframe(pd.DataFrame({"indicateur": list(flags), "valeur": [float(v) for v in flags.values()]}), hide_index=True)

        st.markdown("**Pourquoi ce score ? (valeurs SHAP)**")
        if r["type"] not in ("TRANSFER", "CASH_OUT"):
            st.info("Ce type de transaction n'est pas noté par le modèle (aucune fraude observée) : score nul.")
        else:
            try:
                bundle = load_model()
                X_all = risk_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
                x = row[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
                values, unit, method = compute_shap_values(bundle["model"], x, background=X_all[:2000])
                contribs = top_contributions(values[0], x[0], FEATURE_COLUMNS, k=8)
                table = pd.DataFrame(
                    {
                        "variable": [c["feature"] for c in contribs],
                        "valeur": [c["value"] for c in contribs],
                        "contribution": [c["shap"] for c in contribs],
                        "effet": [c["effect"] for c in contribs],
                        "description": [FEATURE_DOC[c["feature"]][1] for c in contribs],
                    }
                )
                fig = px.bar(table.iloc[::-1], x="contribution", y="variable", orientation="h", color="effet",
                             color_discrete_map={"augmente le risque": "#E45756", "diminue le risque": "#3B7DD8", "sans effet": "#AAAAAA"})
                show_chart(fig)
                st.dataframe(table, hide_index=True)
                st.caption(f"Méthode : {method} ; unité : {unit}. Une contribution explique le score du modèle : "
                           "ce n'est ni une cause, ni une preuve de fraude.")
            except ImportError as exc:
                st.info(str(exc))

# ------------------------------------------------------------------ performance
with tab_perf:
    st.subheader("Performance des modèles")
    st.caption("Mesures sur les transactions TRANSFER et CASH_OUT du jeu sélectionné, au seuil « risque élevé ».")
    y, s = risk_df["isFraud"].to_numpy(), risk_df["score_supervised"].to_numpy()
    if y.sum() == 0 or y.sum() == len(y):
        st.warning("Ce jeu de données ne contient pas les deux classes : mesures impossibles.")
    else:
        m = compute_metrics(y, s, thr_high)
        k = st.columns(7)
        for col, (label, key) in zip(k, [("Précision", "precision"), ("Rappel", "recall"), ("F1", "f1"), ("PR-AUC", "pr_auc"),
                                         ("ROC-AUC", "roc_auc"), ("Taux de faux positifs", "fpr"), ("Taux de faux négatifs", "fnr")]):
            col.metric(label, f"{m[key]:.4f}")

        cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], index=["Réel : normale", "Réel : fraude"],
                          columns=["Prédit : normale", "Prédit : fraude"])
        left, right = st.columns(2)
        with left:
            show_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Matrice de confusion"))
        with right:
            rows = [("Modèle supervisé (" + meta["model"] + ")", y, s)] + [(lab, y, risk_df[col].to_numpy()) for col, lab in ANOMALY_LABELS.items()]
            comp = pd.DataFrame(
                [{"Détecteur": name, "PR-AUC": average_precision_score(yy, ss), "ROC-AUC": roc_auc_score(yy, ss)} for name, yy, ss in rows]
            )
            st.markdown("**Supervisé contre détecteurs d'anomalies**")
            st.dataframe(comp.round(4), hide_index=True)

        perf = performance_by_window(risk_df, thr_high, window=24)
        melted = perf.melt(id_vars=["fenetre", "debut_step"], value_vars=["precision", "rappel"], var_name="mesure", value_name="valeur")
        show_chart(px.line(melted, x="fenetre", y="valeur", color="mesure", markers=True, range_y=[0, 1.05],
                           title="Évolution de la précision et du rappel par jour (24 steps)"))
        st.dataframe(perf, hide_index=True)

    if COMPARISON_PATH.exists():
        st.markdown("**Comparaison des modèles supervisés (étape 5, jeu de test)**")
        comparison = pd.read_csv(COMPARISON_PATH)
        keep = [c for c in ["Modele", "PR-AUC val", "PR-AUC test", "ROC-AUC test", "Precision test", "Rappel test", "F1 test", "FPR test"]
                if c in comparison.columns]
        st.dataframe(comparison[keep].round(4), hide_index=True)

# ------------------------------------------------------------------ graphe
with tab_graph:
    render_graph_tab()

with tab_combined:
    render_combined_tab(df)

with tab_live:
    render_live_tab()
