"""Bootstrap intervals over records and fits."""
from __future__ import annotations

import numpy as np

from .attacks import weighted_auc


def weighted_ap(score: np.ndarray, label: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average precision for each row of record weights, ties handled as one threshold."""
    order = np.argsort(-score, kind="stable")
    s, w = score[order], weights.T[order]
    end = np.concatenate([np.nonzero(np.diff(s))[0], [len(s) - 1]])
    hit = np.cumsum(w * label[order].astype(bool)[:, None], axis=0)[end]
    seen = np.cumsum(w, axis=0)[end]
    gain = np.diff(hit, axis=0, prepend=0)
    precision = hit / np.maximum(seen, 1e-12)
    return np.einsum("ij,ij->j", precision, gain, dtype=np.float64) / np.maximum(hit[-1], 1e-12)


def record_weights(n: int, reps: int, seed: int) -> np.ndarray:
    """How often each record is drawn in each resample."""
    rng = np.random.default_rng([seed, 0])
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(reps)]).astype(np.float32)


def fit_draws(fits: int, reps: int, seed: int) -> np.ndarray:
    return np.random.default_rng([seed, 1]).integers(0, fits, (reps, fits))


def resample(statistic, fits: int, n: int, reps: int, seed: int):
    """Mean of ``statistic(fit, weights)`` over fits: the estimate and its bootstrap draws.

    Records and fits are both redrawn. The same seed gives the same draws, so differences between
    settings that share records and fits are paired.
    """
    point = np.array([statistic(f, np.ones((1, n), dtype=np.float32))[0] for f in range(fits)])
    values = np.empty((reps, fits))
    for start in range(0, reps, 100):
        w = np.asfortranarray(_WEIGHTS.get(n, reps, seed)[start:start + 100])
        for f in range(fits):
            values[start:start + 100, f] = statistic(f, w)
    pick = fit_draws(fits, reps, seed)
    return float(point.mean()), np.take_along_axis(values, pick, axis=1).mean(1)


class _Weights:
    """The last weight matrix, reused across settings of one configuration."""

    def __init__(self):
        self.key, self.value = None, None

    def get(self, n, reps, seed):
        if self.key != (n, reps, seed):
            self.key, self.value = (n, reps, seed), record_weights(n, reps, seed)
        return self.value


_WEIGHTS = _Weights()


def bootstrap_advantage(score: np.ndarray, member: np.ndarray, reps: int, seed: int,
                        subset: np.ndarray | None = None):
    """Attack advantage averaged over fits. ``subset`` restricts it to some records."""
    use = slice(None) if subset is None else np.nonzero(subset)[0]

    def statistic(f, w):
        return 2 * (weighted_auc(score[f][use], member[f][use], w if subset is None else w.T[use].T) - 0.5)

    return resample(statistic, len(score), score.shape[1], reps, seed)


def interval(draws: np.ndarray, level: float = 0.95):
    tail = (1 - level) / 2
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail))
