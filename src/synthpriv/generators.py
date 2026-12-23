"""Non-private generators. Each exposes ``fit(x, rng)`` and ``sample(n, rng)``."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .schema import Schema


class Generator:
    def __init__(self, schema: Schema):
        self.schema = schema

    def fit(self, x: np.ndarray, rng: np.random.Generator) -> "Generator":
        raise NotImplementedError

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


class CopyTraining(Generator):
    """Positive control: returns the training rows in random order."""

    def fit(self, x, rng):
        self.x = x
        return self

    def sample(self, n, rng):
        if n > len(self.x):
            raise ValueError("the control cannot return more rows than it was given")
        return self.x[rng.permutation(len(self.x))[:n]]


class IndependentMarginals(Generator):
    """Each column resampled on its own."""

    def fit(self, x, rng):
        self.x = x
        return self

    def sample(self, n, rng):
        m, d = self.x.shape
        return np.column_stack([self.x[rng.integers(0, m, n), j] for j in range(d)])


class GaussianCopula(Generator):
    """Normal scores with ties broken at random, categoricals ordered by their code."""

    def fit(self, x, rng):
        n, d = x.shape
        z = np.empty_like(x)
        for j in range(d):
            order = np.lexsort((rng.random(n), x[:, j]))
            ranks = np.empty(n)
            ranks[order] = np.arange(n)
            z[:, j] = ndtri((ranks + 0.5) / n)
        corr = np.corrcoef(z, rowvar=False)
        self.chol = np.linalg.cholesky(corr + 1e-9 * np.eye(d))
        self.sorted = np.sort(x, axis=0)
        return self

    def sample(self, n, rng):
        m, d = self.sorted.shape
        u = ndtr(rng.standard_normal((n, d)) @ self.chol.T)
        idx = np.minimum((u * m).astype(np.int64), m - 1)
        return np.take_along_axis(self.sorted, idx, axis=0)


def mutual_information(counts: np.ndarray) -> float:
    """Mutual information in bits of a two-way table of counts."""
    p = counts / counts.sum()
    outer = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
    keep = p > 0
    return float((p[keep] * np.log2(p[keep] / outer[keep])).sum())


def two_way(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> np.ndarray:
    return np.bincount(a * nb + b, minlength=na * nb).reshape(na, nb).astype(float)


def prim(weights: np.ndarray) -> list:
    """Maximum spanning tree as (parent, child) pairs in an order where parents come first."""
    d = len(weights)
    inside = [0]
    edges = []
    while len(inside) < d:
        best = max(
            ((i, j) for i in inside for j in range(d) if j not in inside),
            key=lambda e: weights[e],
        )
        edges.append(best)
        inside.append(best[1])
    return edges


class ChowLiuTree(Generator):
    """Tree-structured network over discretised columns.

    A child value is copied from a random training row that shares the parent's bin, so numeric
    columns keep their observed values.
    """

    def __init__(self, schema, bins: int = 20):
        super().__init__(schema)
        self.bins = bins

    def fit(self, x, rng):
        n, d = x.shape
        self.x = x
        self.codes = np.empty((n, d), dtype=np.int64)
        for j, col in enumerate(self.schema.columns):
            v = x[:, j]
            if col.kind == "num":
                edges = np.unique(np.quantile(v, np.linspace(0, 1, self.bins + 1)[1:-1]))
                v = np.searchsorted(edges, v, side="right")
            self.codes[:, j] = np.unique(v, return_inverse=True)[1]
        size = self.codes.max(0) + 1
        w = np.zeros((d, d))
        for i in range(d):
            for j in range(i + 1, d):
                table = two_way(self.codes[:, i], self.codes[:, j], size[i], size[j])
                w[i, j] = w[j, i] = mutual_information(table)
        self.edges = prim(w)
        self.size = size
        return self

    def sample(self, n, rng):
        m, d = self.x.shape
        row = np.empty((n, d), dtype=np.int64)
        row[:, 0] = rng.integers(0, m, n)
        for parent, child in self.edges:
            want = self.codes[row[:, parent], parent]
            order = np.argsort(self.codes[:, parent], kind="stable")
            count = np.bincount(self.codes[:, parent], minlength=self.size[parent])
            start = np.cumsum(count) - count
            row[:, child] = order[start[want] + (rng.random(n) * count[want]).astype(np.int64)]
        return np.take_along_axis(self.x, row, axis=0)


class SequentialCart(Generator):
    """Column by column tree synthesis, sampling observed values from the matching leaf."""

    def __init__(self, schema, min_leaf: int = 5):
        super().__init__(schema)
        self.min_leaf = min_leaf

    def fit(self, x, rng):
        self.x = x
        self.steps = []
        for j in range(1, x.shape[1]):
            col = self.schema.columns[j]
            # Hundreds of classes make a classification tree very slow, so long code lists are
            # split on their published order instead.
            if col.kind == "cat" and len(col.values) <= 50:
                tree = DecisionTreeClassifier(min_samples_leaf=self.min_leaf, random_state=0)
            else:
                tree = DecisionTreeRegressor(min_samples_leaf=self.min_leaf, random_state=0)
            tree.fit(x[:, :j], x[:, j])
            leaf = tree.apply(x[:, :j])
            order = np.argsort(leaf, kind="stable")
            count = np.bincount(leaf, minlength=tree.tree_.node_count)
            self.steps.append((tree, order, np.cumsum(count) - count, count))
        return self

    def sample(self, n, rng):
        m, d = self.x.shape
        out = np.empty((n, d))
        out[:, 0] = self.x[rng.integers(0, m, n), 0]
        for j, (tree, order, start, count) in enumerate(self.steps, start=1):
            leaf = tree.apply(out[:, :j])
            pick = order[start[leaf] + (rng.random(n) * count[leaf]).astype(np.int64)]
            out[:, j] = self.x[pick, j]
        return out
