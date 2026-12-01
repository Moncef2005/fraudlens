import numpy as np
import pytest

from fraudlens.graph.indicators import (
    component_indicators,
    degree_indicators,
    pagerank,
    select_components,
    unique_edges,
)


def arr(*values):
    return np.array(values, dtype=np.int64)


def test_unique_edges_collapses_duplicates():
    s, d = unique_edges(arr(0, 0, 2), arr(1, 1, 1), n=3)
    assert sorted(zip(s.tolist(), d.tolist())) == [(0, 1), (2, 1)]


def test_degree_indicators_count_transactions_and_distinct_neighbors():
    deg = degree_indicators(arr(0, 0, 2), arr(1, 1, 1), n=3)
    assert deg["out_tx"].tolist() == [2, 0, 1]
    assert deg["in_tx"].tolist() == [0, 3, 0]
    assert deg["in_neighbors"].tolist() == [0, 2, 0]  # le compte 1 recoit de 2 emetteurs distincts
    assert deg["neighbors"].tolist() == [1, 2, 1]


def test_pagerank_sums_to_one_and_ranks_the_sink_first():
    pr = pagerank(arr(0, 2), arr(1, 1), n=3)  # 0 -> 1 et 2 -> 1
    assert pr.sum() == pytest.approx(1.0)
    assert int(np.argmax(pr)) == 1


def test_pagerank_cycle_is_uniform():
    pr = pagerank(arr(0, 1, 2), arr(1, 2, 0), n=3)
    assert np.allclose(pr, 1 / 3)


def test_component_indicators_sizes_and_density():
    comp = component_indicators(arr(0, 1, 3), arr(1, 2, 4), n=6)  # groupes {0,1,2}, {3,4}, {5}
    labels, sizes, density = comp["labels"], comp["sizes"], comp["density"]
    assert len(sizes) == 3
    assert sorted(sizes.tolist()) == [1, 2, 3]
    assert labels[0] == labels[1] == labels[2] != labels[3] == labels[4] != labels[5]
    assert density[labels[0]] == pytest.approx(2 / 3)  # 2 liens sur 3 possibles
    assert density[labels[3]] == pytest.approx(1.0)
    assert density[labels[5]] == 0.0


def test_select_components_respects_bounds_and_is_reproducible():
    sizes = np.array([1, 5, 10, 400, 7, 8])
    has_fraud = np.array([False, True, False, True, True, False])
    fraud_sel, control_sel = select_components(sizes, has_fraud, min_size=3, max_size=300, n_each=5, seed=1)
    assert fraud_sel.tolist() == [1, 4]  # 0 trop petit, 3 trop grand
    assert control_sel.tolist() == [2, 5]
    a, _ = select_components(sizes, has_fraud, 3, 300, n_each=1, seed=1)
    b, _ = select_components(sizes, has_fraud, 3, 300, n_each=1, seed=1)
    assert a.tolist() == b.tolist() and len(a) == 1
