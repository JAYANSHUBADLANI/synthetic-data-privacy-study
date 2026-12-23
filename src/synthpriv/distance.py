"""Mixed-type distance and nearest-neighbour summaries.

Numeric values become their position in the empirical distribution of a reference table that no
generator sees, so heavy-tailed amounts are not squeezed into a corner of the range. A categorical
column contributes 0 for a match and 1 otherwise. The distance is the average over columns.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .schema import Schema


class MixedDistance:
    def __init__(self, schema: Schema, reference: np.ndarray):
        self.num, self.cat = schema.num_idx, schema.cat_idx
        self.d = len(schema.columns)
        self.grid = []
        for j in self.num:
            v = np.sort(reference[:, j])
            u = np.unique(v)
            mid = (np.searchsorted(v, u, "left") + np.searchsorted(v, u, "right")) / (2 * len(v))
            self.grid.append((u, mid))

    def transform(self, x: np.ndarray):
        numeric = np.column_stack([np.interp(x[:, j], *g) for j, g in zip(self.num, self.grid)])
        return numeric, x[:, self.cat]

    def pairwise(self, a, b) -> np.ndarray:
        """Distances between two transformed tables."""
        out = cdist(a[0], b[0], "cityblock")
        out += cdist(a[1], b[1], "hamming") * len(self.cat)
        return out / self.d

    def nearest(self, a, b, k: int, chunk: int = 1000) -> np.ndarray:
        """The k smallest distances from each row of ``a`` to the rows of ``b``, ascending."""
        rows = []
        for s in range(0, len(a[0]), chunk):
            dist = self.pairwise((a[0][s:s + chunk], a[1][s:s + chunk]), b)
            rows.append(np.sort(np.partition(dist, k - 1, axis=1)[:, :k], axis=1))
        return np.vstack(rows)


def dcr_nndr(metric: MixedDistance, queries, train):
    """Median distance to closest record and median nearest-neighbour distance ratio."""
    near = metric.nearest(queries, train, 2)
    ratio = np.where(near[:, 1] > 0, near[:, 0] / np.maximum(near[:, 1], 1e-12), 1.0)
    return float(np.median(near[:, 0])), float(np.median(ratio)), float(np.mean(near[:, 0] == 0))
