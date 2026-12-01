import numpy as np
import pytest

from fraudlens.graph.gnn import edge_inputs, gcn_aggregate, make_phases, mean_aggregators, node_features


def arr(*values):
    return np.array(values, dtype=np.int64)


def test_node_features_counts_and_amounts():
    X = node_features(arr(0, 0), arr(1, 2), np.array([10.0, 5.0]), n=3)
    assert X.shape == (3, 4)
    assert X[0, 1] == pytest.approx(np.log1p(2))  # le compte 0 envoie 2 transactions
    assert X[1, 2] == pytest.approx(np.log1p(10.0))  # le compte 1 recoit 10
    assert X[0, 0] == 0.0  # le compte 0 ne recoit rien


def test_mean_aggregators():
    X = np.array([[1.0], [2.0], [4.0]], dtype=np.float32)
    mean_in, mean_out = mean_aggregators(arr(0, 1), arr(2, 2), n=3, X=X)  # 0 -> 2 et 1 -> 2
    assert mean_in[2, 0] == pytest.approx(1.5)  # moyenne des emetteurs 0 et 1
    assert mean_out[0, 0] == pytest.approx(4.0)  # le compte 0 envoie uniquement au compte 2
    assert mean_in[0, 0] == 0.0  # aucun voisin entrant


def test_gcn_aggregate_on_a_single_edge():
    X = np.array([[1.0], [3.0]], dtype=np.float32)
    out = gcn_aggregate(arr(0), arr(1), n=2, X=X)
    assert np.allclose(out[:, 0], [2.0, 2.0])  # degres 2 avec boucle : poids 1/2 sur chaque terme


def test_phases_context_always_precedes_targets():
    step = np.arange(1, 744)
    for context, target in make_phases(step).values():
        assert step[context].max() < step[target].min()
        assert not (context & target).any()
    train_target = make_phases(step)["train"][1]
    assert step[train_target].min() == 401 and step[train_target].max() == 520


def test_edge_inputs_shapes():
    g = {"X": np.zeros((5, 4), np.float32), "mean_in": np.zeros((5, 4), np.float32),
         "mean_out": np.zeros((5, 4), np.float32), "gcn": np.zeros((5, 4), np.float32)}
    x = np.zeros((3, 28), np.float32)
    u, v = arr(0, 1, 2), arr(3, 4, 4)
    assert edge_inputs("tab", x, u, v, g).shape == (3, 28)
    assert edge_inputs("sage", x, u, v, g).shape == (3, 28 + 24)
    assert edge_inputs("gcn", x, u, v, g).shape == (3, 28 + 8)
    with pytest.raises(ValueError):
        edge_inputs("inconnu", x, u, v, g)
