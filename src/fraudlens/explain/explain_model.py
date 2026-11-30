"""Explicabilite du meilleur modele supervise avec les valeurs SHAP.

Ce que fait le script :
  - importance GLOBALE des variables (moyenne des |valeurs SHAP|), sur la population normale du test
    et sur les fraudes du test ;
  - explications LOCALES : pourquoi une fraude a ete detectee, pourquoi une autre a ete manquee,
    pourquoi une transaction normale a declenche une fausse alerte ;
  - figures et fichier JSON reutilisables par le tableau de bord.

Attention : une valeur SHAP mesure la contribution d'une variable au SCORE DU MODELE. Ce n'est ni une
cause, ni une preuve de fraude.

Usage :
    python -m fraudlens.explain.explain_model
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraudlens.core.config import FIGURES_DIR, RANDOM_STATE, REPORTS_DIR, ROOT_DIR  # noqa: E402
from fraudlens.explain.shap_utils import compute_shap_values, top_contributions  # noqa: E402
from fraudlens.features.build import FEATURE_COLUMNS, FEATURE_DOC  # noqa: E402
from fraudlens.models.train import load_risk  # noqa: E402

MODELS_DIR = ROOT_DIR / "models_store"
N_POPULATION = 5000  # transactions tirees au hasard (prevalence reelle) pour l'importance globale


def plot_summary(values: np.ndarray, X: np.ndarray, title: str) -> None:
    """Graphique de type 'essaim' : une ligne par variable, un point par transaction."""
    mean_abs = np.abs(values).mean(axis=0)
    top = np.argsort(mean_abs)[::-1][:12][::-1]
    rng = np.random.default_rng(RANDOM_STATE)

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = None
    for row, j in enumerate(top):
        colors = pd.Series(X[:, j]).rank(pct=True).to_numpy()
        y = row + rng.uniform(-0.25, 0.25, len(values))
        scatter = ax.scatter(values[:, j], y, c=colors, cmap="coolwarm", s=4, alpha=0.6, vmin=0, vmax=1)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([FEATURE_COLUMNS[j] for j in top])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Valeur SHAP (a droite : augmente le risque de fraude)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, axis="x")
    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Valeur de la variable (bas -> haut)")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "13_shap_summary.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Figure : {path.name}")


def plot_examples(examples: dict) -> None:
    n = len(examples)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n, 4.6), squeeze=False)
    for ax, (label, ex) in zip(axes[0], examples.items()):
        contribs = ex["contributions"][:8][::-1]
        names = [f"{c['feature']} = {c['value']:.3g}" for c in contribs]
        vals = [c["shap"] for c in contribs]
        ax.barh(names, vals, color=["#E45756" if v > 0 else "#3B7DD8" for v in vals])
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"{label}\nscore du modele : {ex['score']:.3f}", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.3, axis="x")
    fig.supxlabel("Contribution (rouge : augmente le risque, bleu : le diminue)", fontsize=9)
    fig.tight_layout()
    path = FIGURES_DIR / "14_shap_examples.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Figure : {path.name}")


def main() -> None:
    model_path = MODELS_DIR / "best_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} introuvable. Lance d'abord : python -m fraudlens.models.train")
    bundle = joblib.load(model_path)
    model, threshold, model_name = bundle["model"], bundle["threshold"], bundle["name"]

    Xte, yte = load_risk("test")
    Xva, _ = load_risk("val")
    scores = model.predict_proba(Xte)[:, 1]
    flagged = scores >= threshold
    print(f"Modele : {model_name} | seuil : {threshold:.4f} | test : {len(yte):,} lignes, {int(yte.sum()):,} fraudes")

    # Transactions a expliquer individuellement
    picks = {}
    tp = np.where((yte == 1) & flagged)[0]
    fn = np.where((yte == 1) & ~flagged)[0]
    fp = np.where((yte == 0) & flagged)[0]
    if len(tp):
        picks["Fraude detectee (vrai positif)"] = int(tp[np.argmax(scores[tp])])
    if len(fn):
        picks["Fraude manquee (faux negatif)"] = int(fn[np.argmin(scores[fn])])
    if len(fp):
        picks["Fausse alerte (faux positif)"] = int(fp[np.argmax(scores[fp])])

    # Lignes pour lesquelles on calcule les valeurs SHAP
    rng = np.random.default_rng(RANDOM_STATE)
    population = rng.choice(len(yte), size=min(N_POPULATION, len(yte)), replace=False)
    frauds = np.where(yte == 1)[0]
    rows = np.unique(np.concatenate([population, frauds, np.array(list(picks.values()), dtype=int)]))
    position = {int(r): i for i, r in enumerate(rows)}

    values, unit, method = compute_shap_values(model, Xte[rows], background=Xva[:2000])
    print(f"Methode : {method} | unite : {unit} | lignes expliquees : {len(rows):,}")

    # Importance globale : population generale et fraudes
    pop_pos = np.array([position[int(r)] for r in population])
    fraud_pos = np.array([position[int(r)] for r in frauds])
    importance = pd.DataFrame(
        {
            "variable": FEATURE_COLUMNS,
            "importance_population": np.abs(values[pop_pos]).mean(axis=0),
            "importance_fraudes": np.abs(values[fraud_pos]).mean(axis=0) if len(fraud_pos) else np.nan,
        }
    ).sort_values("importance_fraudes", ascending=False)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "shap_importance.csv"
    importance.round(6).to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("\nImportance globale (moyenne des |valeurs SHAP|), 12 premieres variables :")
    print(importance.head(12).round(4).to_string(index=False))

    # Explications locales
    examples = {}
    print("\n" + "=" * 90)
    print("EXPLICATIONS LOCALES (les 5 variables qui pesent le plus dans le score)")
    print("=" * 90)
    for label, idx in picks.items():
        contribs = top_contributions(values[position[idx]], Xte[idx], FEATURE_COLUMNS, k=8)
        for c in contribs:
            c["description"] = FEATURE_DOC[c["feature"]][1]
        examples[label] = {
            "score": float(scores[idx]),
            "true_label": int(yte[idx]),
            "contributions": contribs,
        }
        real = "fraude" if yte[idx] == 1 else "normale"
        print(f"\n{label} | score du modele : {scores[idx]:.4f} | etiquette reelle : {real}")
        for c in contribs[:5]:
            sign = "+" if c["shap"] > 1e-9 else "-" if c["shap"] < -1e-9 else "="
            print(f"   {sign} {c['feature']} = {c['value']:.4g} : {c['shap']:+.3f} ({c['effect']})")

    payload = {
        "model": model_name,
        "method": method,
        "unit": unit,
        "threshold": float(threshold),
        "examples": examples,
    }
    json_path = REPORTS_DIR / "shap_examples.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_summary(
        values,
        Xte[rows],
        f"Importance des variables (SHAP) - {model_name} - {N_POPULATION:,} transactions au hasard + toutes les fraudes du test".replace(",", " "),
    )
    plot_examples(examples)
    print(f"\nTableau : {csv_path}")
    print(f"Exemples : {json_path}")
    print("\nRappel : une contribution SHAP explique le score du MODELE ; ce n'est pas une preuve de fraude.")


if __name__ == "__main__":
    main()
