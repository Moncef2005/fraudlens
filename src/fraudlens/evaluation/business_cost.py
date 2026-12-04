"""Evaluation en cout metier : combien d'argent le systeme fait-il economiser ?

Hypotheses (modifiables en ligne de commande) :
  - une alerte sur une vraie fraude permet de la bloquer : on economise son montant ;
  - une fraude non detectee est perdue : on perd son montant ;
  - chaque alerte, vraie ou fausse, coute le temps d'un analyste (--review-cost, par defaut 5 par alerte).
Pour chaque seuil de score de risque (0 a 100), on calcule le gain net :
    gain = montant total de la fraude - (montant des fraudes manquees + cout de revue * nombre d'alertes)
On cherche le seuil qui maximise ce gain et on le compare au seuil actuel (niveau Eleve).

Usage :
    python -m fraudlens.evaluation.business_cost --review-cost 5
Sorties : reports/business_cost.csv, reports/business_cost_summary.json, reports/figures/23_cout_metier.png
"""
import argparse
import json

import numpy as np
import pandas as pd

from fraudlens.core.config import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR

DATA_PATH = PROCESSED_DIR / "dashboard_scored.parquet"
HIGH_LEVEL = "\u00c9lev\u00e9"


def cost_at(score, amount, fraud, threshold: float, review_cost: float) -> dict:
    """Bilan pour une regle : alerte si score >= seuil."""
    alert = score >= threshold
    total_fraud = float(amount[fraud].sum())
    missed = float(amount[fraud & ~alert].sum())
    n_alerts = int(alert.sum())
    cost = missed + review_cost * n_alerts
    return {
        "threshold": float(threshold),
        "alerts": n_alerts,
        "frauds_caught": int((fraud & alert).sum()),
        "frauds_missed": int((fraud & ~alert).sum()),
        "false_alerts": int((~fraud & alert).sum()),
        "amount_saved": total_fraud - missed,
        "amount_missed": missed,
        "review_cost_total": review_cost * n_alerts,
        "net_gain": total_fraud - cost,
    }


def evaluate(df: pd.DataFrame, review_cost: float = 5.0, step: float = 0.5) -> dict:
    """Courbe de gain en fonction du seuil, seuil optimal et comparaison avec le seuil actuel."""
    score = df["risk_score"].to_numpy(dtype=float)
    amount = df["amount"].to_numpy(dtype=float)
    fraud = df["isFraud"].to_numpy(dtype=int) == 1
    grid = np.round(np.arange(0.0, 100.0 + step, step), 6)
    curve = pd.DataFrame([cost_at(score, amount, fraud, t, review_cost) for t in grid])
    best = curve.loc[curve["net_gain"].idxmax()].to_dict()
    high = df["risk_level"].astype(str).to_numpy() == HIGH_LEVEL
    current_threshold = float(score[high].min()) if high.any() else 101.0
    current = cost_at(score, amount, fraud, current_threshold, review_cost)
    total_fraud = float(amount[fraud].sum())
    return {
        "curve": curve,
        "summary": {
            "review_cost": review_cost,
            "transactions": int(len(df)),
            "frauds": int(fraud.sum()),
            "total_fraud_amount": total_fraud,
            "no_model_loss": total_fraud,
            "optimal": best,
            "current_high_level": current,
        },
    }


def plot_curve(curve: pd.DataFrame, summary: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(curve["threshold"], curve["net_gain"], color="#2a6fdb", label="Gain net")
    opt, cur = summary["optimal"], summary["current_high_level"]
    ax.axvline(opt["threshold"], color="#2e9e5b", linestyle="--", label=f"Seuil optimal ({opt['threshold']:.1f})")
    ax.axvline(cur["threshold"], color="#d9534f", linestyle=":", label=f"Seuil actuel ({cur['threshold']:.1f})")
    ax.set_xlabel("Seuil de score de risque (0-100)")
    ax.set_ylabel("Gain net (unites monetaires)")
    ax.set_title("Gain net selon le seuil d'alerte")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluation en cout metier")
    parser.add_argument("--review-cost", type=float, default=5.0)
    args = parser.parse_args(argv)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} introuvable. Lance d'abord : python -m fraudlens.dashboard.prepare_data")
    df = pd.read_parquet(DATA_PATH)
    if "split" in df.columns:
        df = df[df["split"] == "test"]
    missing = {"risk_score", "risk_level", "amount", "isFraud"} - set(df.columns)
    if missing:
        raise KeyError(f"Colonnes manquantes dans {DATA_PATH.name} : {sorted(missing)}")
    result = evaluate(df, args.review_cost)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    result["curve"].to_csv(REPORTS_DIR / "business_cost.csv", index=False)
    (REPORTS_DIR / "business_cost_summary.json").write_text(json.dumps(result["summary"], indent=2), encoding="utf-8")
    plot_curve(result["curve"], result["summary"], FIGURES_DIR / "23_cout_metier.png")
    s, o, c = result["summary"], result["summary"]["optimal"], result["summary"]["current_high_level"]
    print(f"Jeu de test : {s['transactions']:,} transactions, {s['frauds']:,} fraudes, montant total fraude : {s['total_fraud_amount']:,.0f}")
    print(f"Sans modele : perte de {s['no_model_loss']:,.0f}")
    print(f"Seuil actuel (niveau Eleve) {c['threshold']:.1f} : gain net {c['net_gain']:,.0f} | alertes {c['alerts']:,} | fraudes detectees {c['frauds_caught']:,}/{s['frauds']:,}")
    print(f"Seuil optimal {o['threshold']:.1f} : gain net {o['net_gain']:,.0f} | alertes {int(o['alerts']):,} | fraudes detectees {int(o['frauds_caught']):,}/{s['frauds']:,}")
    print("Rapports : reports/business_cost.csv, reports/business_cost_summary.json, reports/figures/23_cout_metier.png")


if __name__ == "__main__":
    main()
