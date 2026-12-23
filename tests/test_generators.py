import math

import numpy as np
import pytest

from synthpriv.generators import (ChowLiuTree, CopyTraining, GaussianCopula, IndependentMarginals,
                                  SequentialCart, mutual_information, prim, two_way)
from synthpriv.private import PrivateMarginals, PrivateTree

PLAIN = [IndependentMarginals, GaussianCopula, ChowLiuTree, SequentialCart]
ALL = [(g, ()) for g in PLAIN] + [(g, (e, 1e-5)) for g in (PrivateMarginals, PrivateTree)
                                  for e in (1.0, math.inf)]


def draw(cls, args, schema, x, seed=3):
    rng = np.random.default_rng(seed)
    return cls(schema, *args).fit(x, rng).sample(len(x), rng)


@pytest.mark.parametrize("cls,args", ALL)
def test_shape_and_domain(cls, args, schema, table):
    s = draw(cls, args, schema, table)
    assert s.shape == table.shape and np.isfinite(s).all()
    for j, c in enumerate(schema.columns):
        if c.kind == "cat":
            assert (s[:, j] == np.floor(s[:, j])).all() and s[:, j].min() >= 0 and s[:, j].max() < c.n_fine


@pytest.mark.parametrize("cls,args", ALL)
def test_same_seed_same_rows(cls, args, schema, table):
    assert (draw(cls, args, schema, table) == draw(cls, args, schema, table)).all()
    assert (draw(cls, args, schema, table) != draw(cls, args, schema, table, seed=4)).any()


@pytest.mark.parametrize("cls", PLAIN)
def test_plain_generators_only_emit_observed_values(cls, schema, table):
    s = draw(cls, (), schema, table)
    for j in range(table.shape[1]):
        assert set(s[:, j]) <= set(table[:, j])


@pytest.mark.parametrize("cls", [GaussianCopula, ChowLiuTree, SequentialCart])
def test_dependence_is_carried_over(cls, schema):
    rng = np.random.default_rng(0)
    x = np.zeros((3000, 5))
    x[:, 0] = rng.integers(18, 91, 3000)
    x[:, 3] = x[:, 0] * 10
    s = draw(cls, (), schema, x)
    assert np.corrcoef(s[:, 0], s[:, 3])[0, 1] > 0.95


def test_independent_marginals_break_dependence(schema):
    x = np.zeros((3000, 5))
    x[:, 0] = np.random.default_rng(0).integers(18, 91, 3000)
    x[:, 3] = x[:, 0] * 10
    s = draw(IndependentMarginals, (), schema, x)
    assert abs(np.corrcoef(s[:, 0], s[:, 3])[0, 1]) < 0.1


def test_copy_returns_training_rows(schema, table):
    s = draw(CopyTraining, (), schema, table)
    assert (np.sort(s, axis=0) == np.sort(table, axis=0)).all()


def test_mutual_information_known_values():
    assert mutual_information(np.array([[5.0, 0], [0, 5]])) == pytest.approx(1.0)
    assert mutual_information(np.ones((3, 4))) == pytest.approx(0.0, abs=1e-12)


def test_two_way_counts():
    assert two_way(np.array([0, 1, 1]), np.array([2, 0, 0]), 2, 3).tolist() == [[0, 0, 1], [2, 0, 0]]


def test_spanning_tree_takes_heaviest_edges():
    w = np.array([[0, 1, 5, 0], [1, 0, 4, 0], [5, 4, 0, 2], [0, 0, 2, 0.0]])
    assert prim(w) == [(0, 2), (2, 1), (2, 3)]
