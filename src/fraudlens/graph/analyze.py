"""Graphe transactionnel : construction, indicateurs de graphe, comparaison fraude / normal, figures.

Graphe : un noeud = un compte, une arete orientee = une transaction (emetteur -> destinataire).
Perimetre : transactions TRANSFER et CASH_OUT (les seules ou la fraude existe), tous les jeux reunis.

ATTENTION : cette analyse est DESCRIPTIVE (comprendre la structure). Elle utilise tout le graphe et les
etiquettes : ses resultats ne servent pas a entrainer un modele. Les modeles de graphe (etape 9)
respecteront le decoupage dans le temps.

Calcul en deux temps, car NetworkX ne peut pas traiter des millions de comptes :
  - tous les comptes : degres, PageRank, composantes connexes (numpy et scipy, rapides) ;
  - un echantillon de petits groupes de comptes (avec et sans fraude) : betweenness, closeness,
    communautes (NetworkX).

Usage :
    python -m fraudlens.graph.analyze
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fraudlens.core.config import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from fraudlens.graph.indicators import (  # noqa: E402
    component_indicators,
    degree_indicators,
    pagerank,
    select_components,
    unique_edges,
)

RISK_TYPES = ["TRANSFER", "CASH_OUT"]
EDGES_PATH = PROCESSED_DIR / "graph_edges.parquet"
COLUMNS = ["tx_id", "step", "type", "amount", "nameOrig", "nameDest", "isFraud"]
MIN_SIZE, MAX_SIZE, N_EACH = 3, 300, 150  # petits groupes echantillonnes pour betweenness et closeness
C_FRAUD, C_NORMAL = "#E45756", "#3B7DD8"


def load_edges() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, int]:
    """Charge les transactions a risque et numerote les comptes. Renvoie (transactions, src, dst, n_comptes)."""
    parts = []
    for split in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} introuvable. Lance d'abord : python -m fraudlens.data.prepare")
        df = pd.read_parquet(path, columns=COLUMNS)
        df = df[df["type"].astype(str).isin(RISK_TYPES)].copy()
        df["split"] = split
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    m = len(df)
    codes, uniques = pd.factorize(pd.concat([df["nameOrig"], df["nameDest"]], ignore_index=True))
    return df, codes[:m].astype(np.int64), codes[m:].astype(np.int64), len(uniques)


def group_table(values: dict[str, np.ndarray], groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Moyenne de chaque indicateur pour chaque groupe de comptes."""
    return pd.DataFrame({g: {k: float(np.mean(v[mask])) if mask.any() else np.nan for k, v in values.items()} for g, mask in groups.items()})


def sample_indicators(src, dst, n, comp, fraud_node, deg, pr_rel, selected):
    """Betweenness, closeness et communautes (NetworkX) sur les groupes echantillonnes."""
    emask = np.isin(comp["labels"][src], selected)
    es, ed = unique_edges(src[emask], dst[emask], n)
    graph = nx.DiGraph()
    graph.add_edges_from(zip(es.tolist(), ed.tolist()))
    und = graph.to_undirected()

    betweenness = nx.betweenness_centrality(und)
    closeness = nx.closeness_centrality(und)
    communities = nx.community.louvain_communities(und, seed=42)
    modularity = nx.community.modularity(und, communities)
    comm_size = {node: len(c) for c in communities for node in c}

    nodes = np.array(sorted(und.nodes()), dtype=np.int64)
    lab = comp["labels"][nodes]
    table = pd.DataFrame(
        {
            "node": nodes,
            "fraud_node": fraud_node[nodes],
            "in_tx": deg["in_tx"][nodes],
            "out_tx": deg["out_tx"][nodes],
            "neighbors": deg["neighbors"][nodes],
            "pagerank_rel": pr_rel[nodes],
            "betweenness": [betweenness[x] for x in nodes],
            "closeness": [closeness[x] for x in nodes],
            "community_size": [comm_size[x] for x in nodes],
            "component_size": comp["sizes"][lab],
            "component_density": comp["density"][lab],
        }
    )
    return graph, und, table, len(communities), modularity


def plot_degrees(deg) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "in_tx", "Transactions reçues par compte"), (axes[1], "out_tx", "Transactions envoyées par compte")):
        values, counts = np.unique(deg[key][deg[key] > 0], return_counts=True)
        ax.scatter(values, counts, s=14, color=C_NORMAL)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Nombre de transactions (échelle log)")
        ax.set_ylabel("Nombre de comptes (échelle log)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "15_degree_distribution.png", dpi=130)
    plt.close(fig)
    print("Figure : 15_degree_distribution.png")


def plot_components(comp, comp_fraud) -> None:
    sizes = comp["sizes"]
    bins = np.unique(np.logspace(np.log10(2), np.log10(max(sizes.max(), 3)), 25).astype(int))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for mask, color, label in ((~comp_fraud, C_NORMAL, "sans fraude"), (comp_fraud, C_FRAUD, "avec fraude")):
        s = sizes[mask & (sizes >= 2)]
        if len(s):
            counts, edges = np.histogram(s, bins=bins)
            ax.step(edges[:-1], counts, where="post", color=color, label=f"Groupes {label} ({len(s):,})".replace(",", " "))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Taille du groupe de comptes reliés (échelle log)")
    ax.set_ylabel("Nombre de groupes (échelle log)")
    ax.set_title("Groupes de comptes reliés entre eux (composantes connexes)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "16_components.png", dpi=130)
    plt.close(fig)
    print("Figure : 16_components.png")


def plot_node_indicators(table: pd.DataFrame) -> None:
    metrics = [("pagerank_rel", "PageRank relatif (échelle log)", True), ("betweenness", "Betweenness", False),
               ("closeness", "Closeness", False), ("neighbors", "Voisins distincts (échelle log)", True)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (col, title, log) in zip(axes, metrics):
        data = [table.loc[~table["fraud_node"], col].to_numpy(), table.loc[table["fraud_node"], col].to_numpy()]
        bp = ax.boxplot([d for d in data if len(d)], patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], (C_NORMAL, C_FRAUD)):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_xticks([1, 2][: len([d for d in data if len(d)])])
        ax.set_xticklabels(["Autres comptes", "Comptes liés à une fraude"][: len([d for d in data if len(d)])], fontsize=8)
        if log:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Indicateurs de graphe (échantillon de groupes de comptes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "17_node_indicators.png", dpi=130)
    plt.close(fig)
    print("Figure : 17_node_indicators.png")


def plot_examples(graph: nx.DiGraph, comp, comp_fraud, fraud_node, selected) -> None:
    """Dessine un groupe avec fraude et un groupe sans fraude de taille voisine."""
    sizes = comp["sizes"]
    fraud_sel = [c for c in selected if comp_fraud[c] and 5 <= sizes[c] <= 30]
    control_sel = [c for c in selected if not comp_fraud[c] and 5 <= sizes[c] <= 30]
    if not fraud_sel or not control_sel:
        print("Pas assez de groupes de taille 5 a 30 pour la figure d'exemples : ignoree.")
        return
    f = max(fraud_sel, key=lambda c: sizes[c])
    c = min(control_sel, key=lambda c_: abs(int(sizes[c_]) - int(sizes[f])))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, comp_id, title in ((axes[0], f, "Groupe avec fraude"), (axes[1], c, "Groupe sans fraude")):
        nodes = [x for x in graph.nodes() if comp["labels"][x] == comp_id]
        sub = graph.subgraph(nodes)
        pos = nx.spring_layout(sub.to_undirected(), seed=42)
        colors = [C_FRAUD if fraud_node[x] else C_NORMAL for x in sub.nodes()]
        nx.draw_networkx_nodes(sub, pos, node_color=colors, node_size=[60 + 40 * sub.degree(x) for x in sub.nodes()], ax=ax)
        nx.draw_networkx_edges(sub, pos, arrows=True, arrowsize=10, alpha=0.6, ax=ax)
        ax.set_title(f"{title} ({len(nodes)} comptes)")
        ax.axis("off")
    fig.suptitle("Rouge : compte lié à une transaction frauduleuse. Flèche : de l'émetteur vers le destinataire.", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "18_graph_examples.png", dpi=130)
    plt.close(fig)
    print("Figure : 18_graph_examples.png")


def main() -> None:
    df, src, dst, n = load_edges()
    fraud_edge = df["isFraud"].to_numpy() == 1
    print(f"Transactions TRANSFER et CASH_OUT : {len(df):,} | comptes : {n:,} | fraudes : {int(fraud_edge.sum()):,}")

    deg = degree_indicators(src, dst, n)
    pr_rel = pagerank(src, dst, n) * n  # 1 = PageRank moyen
    comp = component_indicators(src, dst, n)
    n_comp, sizes, labels = len(comp["sizes"]), comp["sizes"], comp["labels"]
    n_unique = len(unique_edges(src, dst, n)[0])

    fraud_src = np.zeros(n, dtype=bool)
    fraud_dst = np.zeros(n, dtype=bool)
    fraud_src[src[fraud_edge]] = True
    fraud_dst[dst[fraud_edge]] = True
    fraud_node = fraud_src | fraud_dst
    comp_fraud = np.zeros(n_comp, dtype=bool)
    comp_fraud[labels[src[fraud_edge]]] = True
    edge_comp_size = sizes[labels[src]]

    print("\n" + "=" * 90)
    print("STRUCTURE GLOBALE DU GRAPHE")
    print("=" * 90)
    print(f"Aretes distinctes (paires de comptes)  : {n_unique:,}")
    print(f"Groupes de comptes relies (composantes) : {n_comp:,} | plus grand groupe : {int(sizes.max()):,} comptes")
    print(f"Comptes dans un groupe de 2 seulement   : {(sizes[labels] == 2).mean():.1%}")
    print(f"Groupes contenant une fraude            : {int(comp_fraud.sum()):,}")
    print(f"Fraudes isolees (groupe de 2 comptes)   : {(edge_comp_size[fraud_edge] == 2).mean():.1%} des fraudes "
          f"contre {(edge_comp_size[~fraud_edge] == 2).mean():.1%} des transactions normales")

    groups = {"Autres comptes": ~fraud_node, "Emetteurs de fraude": fraud_src, "Destinataires de fraude": fraud_dst}
    values = {
        "Transactions envoyees": deg["out_tx"].astype(float),
        "Transactions recues": deg["in_tx"].astype(float),
        "Voisins distincts": deg["neighbors"].astype(float),
        "PageRank relatif (1 = moyen)": pr_rel,
        "Taille du groupe": sizes[labels].astype(float),
    }
    comparison = group_table(values, groups)
    print("\nMoyennes par type de compte (tous les comptes du graphe) :")
    print(comparison.to_string(float_format=lambda v: f"{v:.5g}"))

    # ---- echantillon de groupes pour betweenness, closeness et communautes
    fraud_sel, control_sel = select_components(sizes, comp_fraud, MIN_SIZE, MAX_SIZE, N_EACH)
    selected = np.concatenate([fraud_sel, control_sel]).astype(np.int64)
    print(f"\nEchantillon NetworkX : {len(fraud_sel)} groupes avec fraude + {len(control_sel)} groupes sans fraude "
          f"(taille {MIN_SIZE} a {MAX_SIZE} comptes)")
    summary = {
        "transactions": int(len(df)), "accounts": int(n), "unique_edges": int(n_unique), "components": int(n_comp),
        "largest_component": int(sizes.max()), "fraud_components": int(comp_fraud.sum()),
        "fraud_share_isolated_pairs": float((edge_comp_size[fraud_edge] == 2).mean()),
        "normal_share_isolated_pairs": float((edge_comp_size[~fraud_edge] == 2).mean()),
        "group_means": comparison.round(6).to_dict(),
    }

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if len(selected):
        graph, und, table, n_comm, modularity = sample_indicators(src, dst, n, comp, fraud_node, deg, pr_rel, selected)
        print(f"Communautes (Louvain) : {n_comm:,} | modularite : {modularity:.3f} | comptes de l'echantillon : {len(table):,}")
        cols = ["in_tx", "out_tx", "neighbors", "pagerank_rel", "betweenness", "closeness", "community_size", "component_size", "component_density"]
        by_group = table.groupby("fraud_node")[cols].mean().rename(index={False: "Autres comptes", True: "Comptes lies a une fraude"})
        print("\nIndicateurs de graphe (echantillon), moyenne par groupe :")
        print(by_group.T.to_string(float_format=lambda v: f"{v:.5g}"))
        table.to_csv(REPORTS_DIR / "graph_node_indicators.csv", index=False, encoding="utf-8-sig")
        summary.update({"sample_communities": int(n_comm), "sample_modularity": float(modularity), "sample_nodes": int(len(table))})
        plot_node_indicators(table)
        plot_examples(graph, comp, comp_fraud, fraud_node, selected)
    else:
        print("Aucun groupe de taille adequate pour l'echantillon NetworkX : etape ignoree.")

    plot_degrees(deg)
    plot_components(comp, comp_fraud)

    # Aretes sauvegardees pour l'etape suivante (modeles de graphe)
    edges = pd.DataFrame(
        {
            "tx_id": df["tx_id"].to_numpy(), "src": src, "dst": dst, "step": df["step"].to_numpy(),
            "amount": df["amount"].to_numpy(dtype=np.float32), "isFraud": df["isFraud"].to_numpy(dtype=np.int8),
            "split": df["split"].to_numpy(),
        }
    )
    edges.to_parquet(EDGES_PATH, index=False)
    summary["n_nodes_total"] = int(n)
    (REPORTS_DIR / "graph_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nAretes sauvegardees : {EDGES_PATH}")
    print(f"Resume : {REPORTS_DIR / 'graph_summary.json'}")
    print("\nRappel : analyse descriptive sur tout le graphe ; les modeles de graphe respecteront le decoupage dans le temps.")


if __name__ == "__main__":
    main()
