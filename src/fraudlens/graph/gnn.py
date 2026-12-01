"""Modeles de graphe a 1 saut (style GraphSAGE et GCN), compares honnetement aux modeles tabulaires.

Probleme : classer chaque TRANSACTION (arete du graphe) en fraude ou non.

Principe de chaque modele de graphe : pour une transaction (emetteur u -> destinataire v), on ajoute aux
variables de l'etape 4 des informations sur le VOISINAGE de u et de v dans le graphe :
  - GraphSAGE : variables de u et v, et moyenne des variables de leurs voisins entrants et sortants ;
  - GCN       : somme ponderee (normalisee par les degres) des variables du compte et de ses voisins.
Pour une seule couche, l'agregation du voisinage n'a aucun parametre a apprendre : la calculer avant
l'entrainement donne exactement le meme resultat qu'une couche GNN (puis un reseau de neurones apprend
a partir de ces entrees). On n'utilise donc pas PyTorch Geometric.

Protocole SANS FUITE (on fige le graphe, puis on predit la periode suivante) :
  - entrainement : graphe des aretes avec step <= 400, cibles = transactions des steps 401 a 520 ;
  - validation   : graphe des aretes avec step <= 520, cibles = transactions des steps 521 a 630 ;
  - test         : graphe des aretes avec step <= 630, cibles = transactions des steps 631 a 743.
Une transaction n'utilise jamais une arete de sa propre periode ni du futur. Aucune etiquette n'entre dans
le graphe. Seuil choisi sur la validation, test utilise une seule fois.

Limites : un seul saut ; peu de comptes se repetent dans PaySim, donc le voisinage est souvent vide.

Usage :
    python -m fraudlens.graph.gnn
"""
import copy
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from fraudlens.core.config import FIGURES_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR  # noqa: E402
from fraudlens.data.prepare import TRAIN_END_STEP, VAL_END_STEP  # noqa: E402
from fraudlens.features.build import FEATURE_COLUMNS  # noqa: E402
from fraudlens.graph.indicators import undirected_unique_edges, unique_edges  # noqa: E402
from fraudlens.models.imbalance import make_booster  # noqa: E402
from fraudlens.models.metrics import best_f1_threshold, compute_metrics  # noqa: E402
from fraudlens.models.transforms import signed_log_money  # noqa: E402

EDGES_PATH = PROCESSED_DIR / "graph_edges.parquet"
CONTEXT_END = 400  # le graphe d'entrainement est fige a ce step
NEG_PER_POS = 50  # reseau de neurones : normales gardees pour une fraude (sous-echantillonnage du train)
MAX_EPOCHS, PATIENCE = 40, 5
CLIP = 10.0


# ------------------------------------------------------------------ phases temporelles
def make_phases(step: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pour chaque phase : (aretes du contexte, aretes cibles). Le contexte precede toujours les cibles."""
    return {
        "train": (step <= CONTEXT_END, (step > CONTEXT_END) & (step <= TRAIN_END_STEP)),
        "val": (step <= TRAIN_END_STEP, (step > TRAIN_END_STEP) & (step <= VAL_END_STEP)),
        "test": (step <= VAL_END_STEP, step > VAL_END_STEP),
    }


# ------------------------------------------------------------------ variables de graphe
def node_features(src: np.ndarray, dst: np.ndarray, amount: np.ndarray, n: int) -> np.ndarray:
    """4 variables par compte : transactions recues et envoyees, montants recus et envoyes (en log)."""
    in_tx = np.bincount(dst, minlength=n)
    out_tx = np.bincount(src, minlength=n)
    in_amt = np.bincount(dst, weights=amount, minlength=n)
    out_amt = np.bincount(src, weights=amount, minlength=n)
    return np.log1p(np.stack([in_tx, out_tx, in_amt, out_amt], axis=1)).astype(np.float32)


def mean_aggregators(src: np.ndarray, dst: np.ndarray, n: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne des variables des voisins entrants et des voisins sortants (agregation de GraphSAGE)."""
    u_src, u_dst = unique_edges(src, dst, n)
    adj = sp.csr_matrix((np.ones(len(u_src), dtype=np.float32), (u_dst, u_src)), shape=(n, n))  # adj[v, u] = 1 si u -> v
    in_deg = np.asarray(adj.sum(axis=1)).ravel()
    out_deg = np.asarray(adj.sum(axis=0)).ravel()
    mean_in = (adj @ X) / np.maximum(in_deg, 1)[:, None]
    mean_out = (adj.T @ X) / np.maximum(out_deg, 1)[:, None]
    return mean_in.astype(np.float32), mean_out.astype(np.float32)


def gcn_aggregate(src: np.ndarray, dst: np.ndarray, n: int, X: np.ndarray) -> np.ndarray:
    """Agregation d'un GCN : D^(-1/2) (A + I) D^(-1/2) X, sur le graphe sans orientation."""
    a, b = undirected_unique_edges(src, dst, n)
    loops = np.arange(n)
    rows, cols = np.concatenate([a, b, loops]), np.concatenate([b, a, loops])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    inv_sqrt = (1.0 / np.sqrt(np.asarray(adj.sum(axis=1)).ravel())).astype(np.float32)
    norm = sp.diags(inv_sqrt) @ adj @ sp.diags(inv_sqrt)
    return (norm @ X).astype(np.float32)


def graph_structures(src, dst, amount, context: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Variables de voisinage calculees UNIQUEMENT avec les aretes du contexte."""
    s, d, a = src[context], dst[context], amount[context]
    X = node_features(s, d, a, n)
    mean_in, mean_out = mean_aggregators(s, d, n, X)
    return {"X": X, "mean_in": mean_in, "mean_out": mean_out, "gcn": gcn_aggregate(s, d, n, X)}


def edge_inputs(kind: str, x_edge: np.ndarray, u: np.ndarray, v: np.ndarray, g: dict[str, np.ndarray]) -> np.ndarray:
    """Entrees d'une transaction : ses variables, puis le voisinage de l'emetteur u et du destinataire v."""
    if kind == "tab":
        return x_edge
    if kind == "sage":
        parts = [x_edge]
        for node in (u, v):
            parts += [g["X"][node], g["mean_in"][node], g["mean_out"][node]]
        return np.hstack(parts)
    if kind == "gcn":
        return np.hstack([x_edge, g["gcn"][u], g["gcn"][v]])
    raise ValueError(f"Type d'entrees inconnu : {kind}")


# ------------------------------------------------------------------ modeles
def make_prep(X_train: np.ndarray):
    """Log signe sur les variables monetaires, standardisation, limitation a +/- CLIP (appris sur le train)."""
    scaler = StandardScaler().fit(signed_log_money(X_train))
    return lambda X: np.clip(scaler.transform(signed_log_money(X)), -CLIP, CLIP).astype(np.float32)


def fit_mlp(Xtr, ytr, Xva, yva, seed: int):
    """Reseau de neurones (128, 64), arret anticipe sur la PR-AUC de validation."""
    rng = np.random.default_rng(seed)
    pos = np.where(ytr == 1)[0]
    neg = np.where(ytr == 0)[0]
    keep = np.concatenate([pos, rng.choice(neg, size=min(len(neg), NEG_PER_POS * len(pos)), replace=False)])
    prep = make_prep(Xtr[keep])
    Xs, ys, Xv = prep(Xtr[keep]), ytr[keep], prep(Xva)

    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=1024, learning_rate_init=1e-3, random_state=seed)
    best, best_auc, wait = None, -1.0, 0
    for _ in range(MAX_EPOCHS):
        mlp.partial_fit(Xs, ys, classes=[0, 1])
        auc = average_precision_score(yva, mlp.predict_proba(Xv)[:, 1])
        if auc > best_auc + 1e-4:
            best, best_auc, wait = copy.deepcopy(mlp), auc, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return lambda X: best.predict_proba(prep(X))[:, 1]


def fit_boosting(Xtr, ytr, Xva, yva, seed: int):
    n_pos = int(ytr.sum())
    name, model, fit = make_booster((len(ytr) - n_pos) / max(n_pos, 1), seed)
    fit(Xtr, ytr, Xva, yva)
    return lambda X: model.predict_proba(X)[:, 1], name


def plot_pr_curves(y_test: np.ndarray, scores: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, s in scores.items():
        precision, recall, _ = precision_recall_curve(y_test, s)
        ax.plot(recall, precision, label=name, lw=1.5)
    ax.axhline(float(np.mean(y_test)), color="grey", ls="--", lw=1, label="Hasard (prevalence)")
    ax.set_xlabel("Rappel")
    ax.set_ylabel("Precision")
    ax.set_title("Modeles de graphe contre modeles tabulaires : courbes precision-rappel (TEST)")
    ax.legend(loc="upper right", fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "19_graph_models_pr_curves.png", dpi=130)
    plt.close(fig)
    print("Figure : 19_graph_models_pr_curves.png")


# ------------------------------------------------------------------ programme principal
def load_data() -> tuple[pd.DataFrame, int]:
    if not EDGES_PATH.exists():
        raise FileNotFoundError(f"{EDGES_PATH} introuvable. Lance d'abord : python -m fraudlens.graph.analyze")
    edges = pd.read_parquet(EDGES_PATH).drop(columns=["amount"])  # le montant vient des variables de l'etape 4
    feats = []
    for split in ("train", "val", "test"):
        path = PROCESSED_DIR / f"features_{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} introuvable. Lance d'abord : python -m fraudlens.features.build")
        feats.append(pd.read_parquet(path, columns=["tx_id"] + FEATURE_COLUMNS))
    data = edges.merge(pd.concat(feats, ignore_index=True), on="tx_id", how="left")
    if data[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Des transactions du graphe n'ont pas de variables : relance les etapes 4 et 8.")
    n = int(max(data["src"].max(), data["dst"].max())) + 1
    return data.sort_values("tx_id").reset_index(drop=True), n


def main() -> None:
    data, n = load_data()
    src, dst = data["src"].to_numpy(), data["dst"].to_numpy()
    amount = data["amount"].to_numpy(dtype=np.float64)
    step = data["step"].to_numpy()
    y_all = data["isFraud"].to_numpy(dtype=np.int8)
    x_all = data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    print(f"Transactions TRANSFER et CASH_OUT : {len(data):,} | comptes : {n:,}")

    phases = make_phases(step)
    inputs, labels = {}, {}
    for phase, (context, target) in phases.items():
        assert step[context].max() < step[target].min()  # le contexte precede toujours les cibles
        g = graph_structures(src, dst, amount, context, n)
        t = np.where(target)[0]
        labels[phase] = y_all[t]
        for kind in ("tab", "sage", "gcn"):
            inputs[(phase, kind)] = edge_inputs(kind, x_all[t], src[t], dst[t], g)
        known = float((g["X"][src[t]].sum(axis=1) > 0).mean()), float((g["X"][dst[t]].sum(axis=1) > 0).mean())
        print(
            f"  {phase:<5} contexte : steps <= {int(step[context].max())} ({int(context.sum()):,} aretes) | cibles : {len(t):,} "
            f"transactions, {int(labels[phase].sum()):,} fraudes | emetteur deja connu : {known[0]:.1%}, destinataire deja connu : {known[1]:.1%}"
        )
        del g

    plan = [
        ("Reseau de neurones (variables seules, sans graphe)", "tab", "mlp"),
        ("GraphSAGE 1 saut + reseau de neurones", "sage", "mlp"),
        ("GCN 1 saut + reseau de neurones", "gcn", "mlp"),
        ("Boosting (variables seules)", "tab", "boost"),
        ("Boosting (variables + graphe)", "sage", "boost"),
    ]
    rows, test_scores = [], {}
    for label, kind, algo in plan:
        print(f"\n>>> {label}")
        Xtr, Xva, Xte = inputs[("train", kind)], inputs[("val", kind)], inputs[("test", kind)]
        t0 = time.perf_counter()
        try:
            if algo == "mlp":
                predict = fit_mlp(Xtr, labels["train"], Xva, labels["val"], RANDOM_STATE)
            else:
                predict, booster_name = fit_boosting(Xtr, labels["train"], Xva, labels["val"], RANDOM_STATE)
                label = label.replace("Boosting", booster_name)
        except RuntimeError as exc:
            print(f"    ignore : {exc}")
            continue
        fit_time = time.perf_counter() - t0

        s_val, s_test = predict(Xva), predict(Xte)
        thr = best_f1_threshold(labels["val"], s_val)
        mv, mt = compute_metrics(labels["val"], s_val, thr), compute_metrics(labels["test"], s_test, thr)
        test_scores[label] = s_test
        rows.append(
            {
                "Modele": label, "Entrees": f"{Xtr.shape[1]} variables", "PR-AUC val": mv["pr_auc"],
                "PR-AUC test": mt["pr_auc"], "ROC-AUC test": mt["roc_auc"], "Precision test": mt["precision"],
                "Rappel test": mt["recall"], "F1 test": mt["f1"], "FP": mt["fp"], "FN": mt["fn"], "Entrainement (s)": fit_time,
            }
        )
        print(f"    val : PR-AUC {mv['pr_auc']:.4f} || test : PR-AUC {mt['pr_auc']:.4f}, precision {mt['precision']:.4f}, "
              f"rappel {mt['recall']:.4f}, F1 {mt['f1']:.4f} | {fit_time:.0f} s")

    results = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "graph_models_comparison.csv"
    results.round(6).to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 110)
    print("MODELES DE GRAPHE CONTRE MODELES TABULAIRES (memes donnees d'entrainement : steps 401 a 520)")
    print("=" * 110)
    print(results[["Modele", "Entrees", "PR-AUC val", "PR-AUC test", "Precision test", "Rappel test", "F1 test", "FP", "FN"]]
          .round(4).to_string(index=False))
    print(f"\nPrevalence de la fraude sur le test : {labels['test'].mean():.4%} (PR-AUC du hasard)")
    print("Attention : si deux modeles different de quelques milliemes, c'est probablement du bruit (une seule graine).")
    print("Comparer surtout : sans graphe contre avec graphe, pour un meme type de modele.")

    plot_pr_curves(labels["test"], test_scores)
    print(f"Tableau : {csv_path}")


if __name__ == "__main__":
    main()
