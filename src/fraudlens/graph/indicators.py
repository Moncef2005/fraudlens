"""Indicateurs de graphe calcules avec numpy et scipy (rapides meme avec des millions de comptes).

Graphe : un noeud = un compte, une arete orientee = une transaction (emetteur -> destinataire).
Les noeuds sont numerotes de 0 a n-1.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def unique_edges(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Aretes orientees distinctes (plusieurs transactions entre deux memes comptes comptent pour une)."""
    key = np.unique(src.astype(np.int64) * n + dst.astype(np.int64))
    return key // n, key % n


def undirected_unique_edges(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Aretes distinctes sans orientation, sans boucle (a < b)."""
    lo, hi = np.minimum(src, dst).astype(np.int64), np.maximum(src, dst).astype(np.int64)
    keep = lo != hi
    key = np.unique(lo[keep] * n + hi[keep])
    return key // n, key % n


def degree_indicators(src: np.ndarray, dst: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Nombre de transactions et de voisins distincts de chaque compte."""
    u_src, u_dst = unique_edges(src, dst, n)
    a, b = undirected_unique_edges(src, dst, n)
    return {
        "out_tx": np.bincount(src, minlength=n),  # transactions envoyees
        "in_tx": np.bincount(dst, minlength=n),  # transactions recues
        "out_neighbors": np.bincount(u_src, minlength=n),  # destinataires distincts
        "in_neighbors": np.bincount(u_dst, minlength=n),  # emetteurs distincts
        "neighbors": np.bincount(a, minlength=n) + np.bincount(b, minlength=n),  # voisins distincts (sans orientation)
    }


def pagerank(src: np.ndarray, dst: np.ndarray, n: int, damping: float = 0.85, iterations: int = 50, tol: float = 1e-10) -> np.ndarray:
    """PageRank par iteration de puissance (matrice creuse). La somme des valeurs vaut 1."""
    u_src, u_dst = unique_edges(src, dst, n)
    out_deg = np.bincount(u_src, minlength=n).astype(np.float64)
    weights = 1.0 / out_deg[u_src]
    transition = sp.csr_matrix((weights, (u_dst, u_src)), shape=(n, n))
    dangling = out_deg == 0  # comptes qui n'envoient rien : leur poids est redistribue a tous
    pr = np.full(n, 1.0 / n)
    for _ in range(iterations):
        new = damping * (transition @ pr + pr[dangling].sum() / n) + (1.0 - damping) / n
        if np.abs(new - pr).sum() < tol:
            pr = new
            break
        pr = new
    return pr


def component_indicators(src: np.ndarray, dst: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Composantes faiblement connexes : groupes de comptes relies entre eux (sans tenir compte du sens)."""
    u_src, u_dst = unique_edges(src, dst, n)
    graph = sp.coo_matrix((np.ones(len(u_src), dtype=np.int8), (u_src, u_dst)), shape=(n, n))
    n_comp, labels = connected_components(graph, directed=True, connection="weak")
    sizes = np.bincount(labels, minlength=n_comp)
    a, _ = undirected_unique_edges(src, dst, n)
    edges_per_comp = np.bincount(labels[a], minlength=n_comp)
    pairs = sizes.astype(np.float64) * (sizes - 1)
    density = np.divide(2.0 * edges_per_comp, pairs, out=np.zeros(n_comp), where=pairs > 0)
    return {"labels": labels, "sizes": sizes, "edges": edges_per_comp, "density": density}


def select_components(
    sizes: np.ndarray, has_fraud: np.ndarray, min_size: int, max_size: int, n_each: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Tire au hasard n_each composantes avec fraude et n_each sans fraude, de taille bornee."""
    rng = np.random.default_rng(seed)
    candidates = (sizes >= min_size) & (sizes <= max_size)
    fraud_ids = np.where(candidates & has_fraud)[0]
    control_ids = np.where(candidates & ~has_fraud)[0]
    pick = lambda ids: np.sort(rng.choice(ids, size=min(n_each, len(ids)), replace=False)) if len(ids) else ids  # noqa: E731
    return pick(fraud_ids), pick(control_ids)
