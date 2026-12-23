"""Differentially private generators and their accounting.

Neighbouring tables differ by replacing one row, and the number of rows is public. All budgets are
tracked in zero-concentrated differential privacy (rho), which adds up across queries, and are
converted once to (epsilon, delta).
"""
from __future__ import annotations

import math

import numpy as np

from .generators import Generator, mutual_information, two_way
from .schema import Schema


def rho_to_epsilon(rho: float, delta: float) -> float:
    return rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))


def epsilon_to_rho(epsilon: float, delta: float) -> float:
    """Largest rho whose conversion does not exceed epsilon."""
    if math.isinf(epsilon):
        return math.inf
    log_term = math.log(1.0 / delta)
    return (math.sqrt(log_term + epsilon) - math.sqrt(log_term)) ** 2


def gaussian_sigma(l2_sensitivity: float, rho: float) -> float:
    return 0.0 if math.isinf(rho) else l2_sensitivity / math.sqrt(2.0 * rho)


def exponential_epsilon(rho: float) -> float:
    """An epsilon-DP exponential mechanism satisfies (epsilon^2 / 8)-zCDP."""
    return math.sqrt(8.0 * rho)


def mi_sensitivity(n: int) -> float:
    """Bound in bits on the change in mutual information when one of n rows is replaced.

    General, non-binary case from PrivBayes (Zhang et al., 2017).
    """
    return (2.0 / n) * math.log2((n + 1) / 2) + ((n - 1) / n) * math.log2((n + 1) / (n - 1))


def project_to_simplex(v: np.ndarray, total: float) -> np.ndarray:
    """Closest non-negative vector with the given sum. Post-processing, so it costs no budget."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - total
    k = np.nonzero(u - css / np.arange(1, len(u) + 1) > 0)[0][-1]
    return np.maximum(v - css[k] / (k + 1), 0.0)


def _noisy(counts: np.ndarray, sigma: float, rng) -> np.ndarray:
    if sigma == 0.0:
        return counts.astype(float)
    noisy = counts + rng.normal(0.0, sigma, counts.shape)
    return project_to_simplex(noisy.ravel(), float(counts.sum())).reshape(counts.shape)


def _draw(p: np.ndarray, n: int, rng) -> np.ndarray:
    cdf = np.cumsum(p)
    return np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1], side="right"), len(p) - 1)


class _Binned(Generator):
    """Shared handling of one-way counts over the declared fine bins."""

    def __init__(self, schema: Schema, epsilon: float, delta: float):
        super().__init__(schema)
        self.epsilon, self.delta = epsilon, delta
        self.rho = epsilon_to_rho(epsilon, delta)

    def _one_way(self, x, rho, rng):
        d = x.shape[1]
        # Replacing a row moves two cells by one in each of d histograms.
        sigma = gaussian_sigma(math.sqrt(2.0 * d), rho)
        self.fine = [
            _noisy(np.bincount(c.to_fine(x[:, j]), minlength=c.n_fine), sigma, rng)
            for j, c in enumerate(self.schema.columns)
        ]

    def _values(self, j: int, fine: np.ndarray, rng) -> np.ndarray:
        """Turn fine bins into values: the category, or a whole number drawn inside the bin."""
        col = self.schema.columns[j]
        if col.kind == "cat":
            return fine.astype(float)
        edges = np.asarray(col.fine)
        lo, hi = edges[fine], edges[fine + 1]
        return np.floor(lo + rng.random(len(fine)) * (hi - lo))


class PrivateMarginals(_Binned):
    """Independent columns from noisy one-way counts."""

    def fit(self, x, rng):
        self._one_way(x, self.rho, rng)
        return self

    def sample(self, n, rng):
        return np.column_stack(
            [self._values(j, _draw(p, n, rng), rng) for j, p in enumerate(self.fine)]
        )


class PrivateTree(_Binned):
    """Chow-Liu tree with a private structure and noisy counts.

    The budget is split in three equal parts: choosing the d-1 edges with the exponential mechanism,
    d one-way tables on fine bins, and d-1 two-way tables on coarse bins. A coarse bin is refined
    with the one-way table of its column.
    """

    def fit(self, x, rng):
        n, d = x.shape
        part = self.rho / 3.0
        self._one_way(x, part, rng)
        cols = self.schema.columns
        coarse = np.column_stack([c.to_coarse(x[:, j]) for j, c in enumerate(cols)])
        size = [c.n_coarse for c in cols]
        tables = {}
        score = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                t = two_way(coarse[:, i], coarse[:, j], size[i], size[j])
                tables[i, j], tables[j, i] = t, t.T
                score[i, j] = score[j, i] = mutual_information(t)
        self.edges = self._select(score, n, part, rng)
        # d-1 tables, two cells moved by one in each.
        sigma = gaussian_sigma(math.sqrt(2.0 * (d - 1)), part)
        self.joint = {e: _noisy(tables[e], sigma, rng) for e in self.edges}
        return self

    @staticmethod
    def _select(score, n, rho, rng) -> list:
        d = len(score)
        eps_step = exponential_epsilon(rho / (d - 1))
        inside, edges = [0], []
        while len(inside) < d:
            options = [(i, j) for i in inside for j in range(d) if j not in inside]
            q = np.array([score[e] for e in options])
            if not math.isinf(eps_step):
                q = q * eps_step / (2.0 * mi_sensitivity(n)) + rng.gumbel(size=len(q))
            best = options[int(np.argmax(q))]
            edges.append(best)
            inside.append(best[1])
        return edges

    def _refine(self, j, coarse, rng):
        """Draw a fine bin inside each coarse bin, in proportion to the one-way table."""
        groups = np.asarray(self.schema.columns[j].coarse)
        fine = np.empty(len(coarse), dtype=np.int64)
        for g in np.unique(coarse):
            inside = np.nonzero(groups == g)[0]
            p = self.fine[j][inside]
            if p.sum() <= 0:
                p = np.ones(len(inside))
            where = coarse == g
            fine[where] = inside[_draw(p, int(where.sum()), rng)]
        return fine

    def sample(self, n, rng):
        cols = self.schema.columns
        marginal = [np.bincount(c.coarse, weights=self.fine[j], minlength=c.n_coarse)
                    for j, c in enumerate(cols)]
        coarse = np.empty((n, len(cols)), dtype=np.int64)
        coarse[:, 0] = _draw(marginal[0], n, rng)
        for parent, child in self.edges:
            table = self.joint[parent, child]
            for g in np.unique(coarse[:, parent]):
                where = coarse[:, parent] == g
                p = table[g] if table[g].sum() > 0 else marginal[child]
                coarse[where, child] = _draw(p, int(where.sum()), rng)
        return np.column_stack(
            [self._values(j, self._refine(j, coarse[:, j], rng), rng) for j in range(len(cols))]
        )
