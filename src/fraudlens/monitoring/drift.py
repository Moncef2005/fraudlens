
"""Surveillance de la derive des donnees (cahier des charges, niveau 3 : monitoring).

Question posee : les donnees qui arrivent ressemblent-elles encore a celles de l'entrainement ?
Reference = jeu d'entrainement (features_train.parquet). On le compare a :
  - la validation et le test (vue d'ensemble) ;
  - des fenetres consecutives du test (evolution dans le temps).
Deux mesures par variable :
  - PSI (Population Stability Index) : < 0,10 stable | 0,10 a 0,25 derive moderee | > 0,25 derive forte ;
  - KS (Kolmogorov-Smirnov) : plus grand ecart entre les deux distributions (0 = identiques, 1 = totalement differentes).
Sorties : reports/drift_report.csv, reports/drift_windows.csv, reports/drift_summary.json,
          reports/figures/21_drift_psi.png, reports/figures/22_drift_windows.png
Lancer : python -m fraudlens.monitoring.drift
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from fraudlens.core.config import FIGURES_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR

NOT_FEATURES = {"tx_id", "step", "isFraud", "isFlaggedFraud"}
PSI_MODERATE, PSI_HIGH = 0.10, 0.25
MAX_ROWS = 200_000      # echantillon par jeu (PSI et KS convergent bien avant)
WINDOW_STEPS = 50       # taille d'une fenetre temporelle du test
EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index entre deux echantillons d'une meme variable."""
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    values = np.unique(ref)
    if len(values) <= bins:                       # variable binaire / a peu de valeurs : une classe par valeur
        edges = np.concatenate([[-np.inf], (values[:-1] + values[1:]) / 2, [np.inf]])
    else:                                         # variable continue : classes de meme effectif sur la reference
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], edges, [np.inf]])
    p = np.histogram(ref, bins=edges)[0] / len(ref)
    q = np.histogram(cur, bins=edges)[0] / len(cur)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def verdict(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    return "stable" if value < PSI_MODERATE else ("derive moderee" if value < PSI_HIGH else "derive forte")


def compare(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for col in features:
        r, c = reference[col].to_numpy(), current[col].to_numpy()
        value = psi(r, c)
        ks = float(ks_2samp(r, c).statistic) if len(r) and len(c) else float("nan")
        rows.append({"variable": col, "psi": value, "ks": ks, "verdict": verdict(value)})
    return pd.DataFrame(rows)


def _sample(df: pd.DataFrame) -> pd.DataFrame:
    return df if len(df) <= MAX_ROWS else df.sample(MAX_ROWS, random_state=RANDOM_STATE)


def _load(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"features_{name}.parquet"
    if not path.exists():
        raise SystemExit(f"Fichier introuvable : {path} (lance d'abord l'etape de construction des variables).")
    return pd.read_parquet(path)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train, val, test = _load("train"), _load("val"), _load("test")
    features = [c for c in train.columns if c not in NOT_FEATURES and pd.api.types.is_numeric_dtype(train[c])]
    ref = _sample(train)
    print(f"Reference : entrainement ({len(train):,} lignes) | {len(features)} variables surveillees")

    # 1) vue d'ensemble : entrainement vs validation, entrainement vs test
    parts = []
    for name, df in (("validation", val), ("test", test)):
        res = compare(ref, _sample(df), features)
        res.insert(0, "jeu", name)
        parts.append(res)
    report = pd.concat(parts, ignore_index=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORTS_DIR / "drift_report.csv", index=False, encoding="utf-8-sig")

    # 2) evolution dans le temps : fenetres consecutives du test
    wrows = []
    steps = test["step"].to_numpy()
    start = int(steps.min())
    for lo in range(start, int(steps.max()) + 1, WINDOW_STEPS):
        win = test[(steps >= lo) & (steps < lo + WINDOW_STEPS)]
        if len(win) < 500:
            continue
        res = compare(ref, _sample(win), features)
        wrows.append({
            "fenetre": f"{lo}-{lo + WINDOW_STEPS - 1}", "lignes": len(win),
            "psi_max": float(res["psi"].max()), "variable_max": res.loc[res["psi"].idxmax(), "variable"],
            "nb_derive_forte": int((res["psi"] >= PSI_HIGH).sum()),
            "taux_fraude": float(win["isFraud"].mean()) if "isFraud" in win else float("nan"),
        })
    windows = pd.DataFrame(wrows)
    windows.to_csv(REPORTS_DIR / "drift_windows.csv", index=False, encoding="utf-8-sig")

    # affichage
    for name in ("validation", "test"):
        sub = report[report["jeu"] == name].sort_values("psi", ascending=False)
        counts = sub["verdict"].value_counts().to_dict()
        print(f"\nEntrainement vs {name} : {counts}")
        print(sub.head(6)[["variable", "psi", "ks", "verdict"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if len(windows):
        print("\nEvolution dans le temps (test, fenetres de 50 steps) :")
        print(windows.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    rate_ref = float(train["isFraud"].mean()) if "isFraud" in train else float("nan")

    # figures
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sub = report[report["jeu"] == "test"].sort_values("psi")
    colors = ["#c0392b" if v >= PSI_HIGH else "#e67e22" if v >= PSI_MODERATE else "#2e86c1" for v in sub["psi"]]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(sub))))
    ax.barh(sub["variable"], sub["psi"], color=colors)
    ax.axvline(PSI_MODERATE, color="gray", ls="--", lw=1)
    ax.axvline(PSI_HIGH, color="gray", ls="--", lw=1)
    ax.set_xlabel("PSI (entrainement vs test) : seuils 0,10 et 0,25")
    ax.set_title("Derive des variables : entrainement vs test")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "21_drift_psi.png", dpi=130)
    plt.close(fig)
    if len(windows):
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(windows["fenetre"], windows["psi_max"], marker="o", color="#2e86c1")
        ax.axhline(PSI_HIGH, color="gray", ls="--", lw=1)
        ax.set_ylabel("PSI maximal sur les variables")
        ax.set_title("Derive au fil du temps (fenetres de 50 steps du test)")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "22_drift_windows.png", dpi=130)
        plt.close(fig)

    summary = {
        "reference": "features_train", "psi_thresholds": {"moderate": PSI_MODERATE, "high": PSI_HIGH},
        "fraud_rate_train": rate_ref,
        "fraud_rate_val": float(val["isFraud"].mean()) if "isFraud" in val else None,
        "fraud_rate_test": float(test["isFraud"].mean()) if "isFraud" in test else None,
        "by_dataset": {
            n: {"stable": int((g["psi"] < PSI_MODERATE).sum()),
                "moderate": int(((g["psi"] >= PSI_MODERATE) & (g["psi"] < PSI_HIGH)).sum()),
                "high": int((g["psi"] >= PSI_HIGH).sum()),
                "psi_max": float(g["psi"].max()), "variable_max": g.loc[g["psi"].idxmax(), "variable"]}
            for n, g in report.groupby("jeu")},
    }
    (REPORTS_DIR / "drift_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nFichiers : reports/drift_report.csv, drift_windows.csv, drift_summary.json, figures 21 et 22")


if __name__ == "__main__":
    main()
