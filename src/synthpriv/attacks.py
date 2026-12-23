"""Membership inference from a released synthetic table.

``record_features`` describes how strongly each candidate record shows up in one synthetic table.
``calibrated_scores`` compares that with the same record's values in shadow tables whose generators
did or did not see it.
"""
from __future__ import annotations

import numpy as np

from .distance import MixedDistance
from .schema import Schema

FEATURES = ("nearest", "near5", "one_way", "two_way")


def record_features(schema: Schema, metric: MixedDistance, records: np.ndarray, records_t,
                    synthetic: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Four closeness measures per record, each larger when the table holds more like it."""
    near = metric.nearest(records_t, metric.transform(synthetic), 5, chunk)
    floor = 1e-3
    out = np.zeros((len(records), 4), dtype=np.float32)
    out[:, 0] = -np.log(near[:, 0] + floor)
    out[:, 1] = -np.log(near.mean(1) + floor)
    cols = schema.columns
    fine_r = [c.to_fine(records[:, j]) for j, c in enumerate(cols)]
    fine_s = [c.to_fine(synthetic[:, j]) for j, c in enumerate(cols)]
    for j, c in enumerate(cols):
        out[:, 2] += np.log1p(np.bincount(fine_s[j], minlength=c.n_fine)[fine_r[j]])
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            nj = cols[j].n_fine
            table = np.bincount(fine_s[i] * nj + fine_s[j], minlength=cols[i].n_fine * nj)
            out[:, 3] += np.log1p(table[fine_r[i] * nj + fine_r[j]])
    return out


def calibrated_scores(target: np.ndarray, shadows: np.ndarray, member: np.ndarray,
                      leave_out: int | None = None) -> np.ndarray:
    """Likelihood-ratio style score of each record in one target table.

    ``shadows`` has shape (fits, records, features) and ``member`` (fits, records). Per-record shifts
    are estimated from few shadows, so they are pulled towards the average shift by an amount set by
    their own sampling noise.
    """
    keep = np.ones(len(shadows), dtype=bool)
    if leave_out is not None:
        keep[leave_out] = False
    x = shadows[keep].astype(np.float64)
    m = member[keep][:, :, None].astype(np.float64)
    n_in, n_out = m.sum(0), (1 - m).sum(0)
    mean_in = (x * m).sum(0) / np.maximum(n_in, 1)
    mean_out = (x * (1 - m)).sum(0) / np.maximum(n_out, 1)
    resid = x - np.where(m > 0, mean_in, mean_out)
    var = (resid ** 2).sum(0) / np.maximum(n_in + n_out - 2, 1)
    typical = var.mean(0)
    sd = np.sqrt((var + typical) / 2 + 1e-12)
    shift = (mean_in - mean_out) / sd
    noise = 1.0 / np.maximum(n_in, 1) + 1.0 / np.maximum(n_out, 1)
    centre = shift.mean(0)
    spread = np.maximum(((shift - centre) ** 2 - noise).mean(0), 0.0)
    shift = centre + (shift - centre) * spread / (spread + noise)
    r = (resid / sd).reshape(-1, x.shape[2])
    corr = r.T @ r / len(r)
    precision = np.linalg.inv(corr + 0.05 * np.eye(len(corr)))
    z = (target - (mean_in + mean_out) / 2) / sd
    return np.einsum("ij,jk,ik->i", shift, precision, z)


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve with ties counted as one half."""
    return float(weighted_auc(score, label, np.ones((1, len(score))))[0])


def weighted_auc(score: np.ndarray, label: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUC for each row of integer or real record weights. Used by the record bootstrap.

    Fast when ``weights`` is in Fortran order, because all rows are then read together per record.
    """
    label = label.astype(bool)
    neg, pos = np.nonzero(~label)[0], np.nonzero(label)[0]
    neg = neg[np.argsort(score[neg], kind="stable")]
    w = weights.T
    below = np.zeros((len(neg) + 1, w.shape[1]), dtype=w.dtype)
    np.cumsum(w[neg], axis=0, out=below[1:])
    left = np.searchsorted(score[neg], score[pos], side="left")
    right = np.searchsorted(score[neg], score[pos], side="right")
    wins = below[left]
    if np.any(left != right):
        wins = (wins + below[right]) / 2
    w_pos = w[pos]
    total = w_pos.sum(0, dtype=np.float64) * below[-1]
    won = np.einsum("ij,ij->j", wins, w_pos, dtype=np.float64)
    return won / np.where(total > 0, total, np.nan)


def advantage(score: np.ndarray, label: np.ndarray) -> float:
    return 2.0 * (auc(score, label) - 0.5)


def tpr_at_fpr(score: np.ndarray, label: np.ndarray, fpr: float = 0.01) -> float:
    """Share of members scoring strictly above the (1 - fpr) quantile of non-members."""
    neg = np.sort(score[~label])
    cut = neg[min(int(np.ceil((1 - fpr) * len(neg))), len(neg) - 1)]
    return float((score[label] > cut).mean())


def verbatim(records: np.ndarray, synthetic: np.ndarray) -> np.ndarray:
    """Whether each record appears exactly in the synthetic table."""
    present = {row.tobytes() for row in np.ascontiguousarray(synthetic)}
    return np.fromiter((row.tobytes() in present for row in np.ascontiguousarray(records)), bool, len(records))
