import math

import numpy as np
import pytest

from synthpriv.generators import mutual_information
from synthpriv.private import (PrivateTree, epsilon_to_rho, exponential_epsilon, gaussian_sigma,
                               mi_sensitivity, project_to_simplex, rho_to_epsilon)


def test_conversion_by_hand():
    # rho = 0.01, delta = e^-9: 0.01 + 2 * sqrt(0.09) = 0.61
    assert rho_to_epsilon(0.01, math.exp(-9)) == pytest.approx(0.61)


@pytest.mark.parametrize("eps", [0.5, 1, 2, 4, 8])
def test_conversion_round_trip(eps):
    assert rho_to_epsilon(epsilon_to_rho(eps, 1e-5), 1e-5) == pytest.approx(eps)


def test_noise_by_hand():
    # Two cells move by one in each of 8 tables: sensitivity 4. rho = 0.5 gives sigma 4.
    assert gaussian_sigma(math.sqrt(2 * 8), 0.5) == pytest.approx(4.0)
    assert gaussian_sigma(4.0, math.inf) == 0.0
    assert exponential_epsilon(0.5) == pytest.approx(2.0)


def test_histogram_sensitivity_matches_a_replaced_row(schema, table):
    other = table.copy()
    other[0] = [90, 39, 3, 0, 1 - table[0, 4]]
    gap = 0.0
    for j, c in enumerate(schema.columns):
        a, b = (np.bincount(c.to_fine(t[:, j]), minlength=c.n_fine) for t in (table, other))
        gap += ((a - b) ** 2).sum()
    assert math.sqrt(gap) <= math.sqrt(2 * table.shape[1]) + 1e-12


@pytest.mark.parametrize("n", [5, 20, 200])
def test_mi_bound_holds_for_random_neighbours(n):
    rng = np.random.default_rng(n)
    worst = 0.0
    for _ in range(3000):
        k = rng.integers(2, 6)
        a = rng.integers(0, k, n)
        b = np.where(rng.random(n) < rng.random(), a, rng.integers(0, k, n))
        t = np.zeros((k, k))
        np.add.at(t, (a, b), 1)
        u = t.copy()
        i = rng.integers(n)
        u[a[i], b[i]] -= 1
        u[rng.integers(k), rng.integers(k)] += 1
        worst = max(worst, abs(mutual_information(t) - mutual_information(u)))
    assert 0 < worst <= mi_sensitivity(n)


def test_simplex_projection():
    p = project_to_simplex(np.array([3.0, -1.0, 1.0]), 2.0)
    assert p.tolist() == [2.0, 0.0, 0.0]
    v = np.random.default_rng(0).normal(size=50)
    q = project_to_simplex(v, 7.0)
    assert q.min() >= 0 and q.sum() == pytest.approx(7.0)


def test_private_structure_varies_at_small_budget_only(schema, table):
    def trees(eps):
        return {tuple(PrivateTree(schema, eps, 1e-5).fit(table, np.random.default_rng(s)).edges) for s in range(8)}
    assert len(trees(math.inf)) == 1
    assert len(trees(0.5)) > 1


def test_every_column_is_reached_once(schema, table):
    edges = PrivateTree(schema, 1.0, 1e-5).fit(table, np.random.default_rng(0)).edges
    seen = {0}
    for parent, child in edges:
        assert parent in seen and child not in seen
        seen.add(child)
    assert seen == set(range(5))
