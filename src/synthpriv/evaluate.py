"""Downstream utility, statistical fidelity and attribute inference."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .generators import two_way
from .schema import Schema


def one_hot(schema: Schema, x: np.ndarray, metric, skip: int):
    """Sparse design matrix over the declared domains, numerics on the distance scale."""
    parts = [sparse.csr_matrix(metric.transform(x)[0])]
    rows = np.arange(len(x))
    for j in schema.cat_idx:
        if j != skip:
            shape = (len(x), schema.columns[j].n_fine)
            parts.append(sparse.csr_matrix((np.ones(len(x)), (rows, x[:, j].astype(int))), shape))
    return sparse.hstack(parts).tocsr()


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-width probability bins."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    size = np.bincount(b, minlength=bins)
    gap = np.abs(np.bincount(b, weights=y, minlength=bins) - np.bincount(b, weights=p, minlength=bins))
    return float(gap[size > 0].sum() / len(y))


def downstream(schema: Schema, metric, train: np.ndarray, test: np.ndarray, seed: int) -> dict:
    """Test-set probabilities of each learner after training on ``train``."""
    t = schema.index(schema.target)
    y = train[:, t].astype(int)
    prevalence = np.full(len(test), y.mean())
    if y.min() == y.max():
        return {m: prevalence for m in ("logistic", "forest", "boosting", "prevalence")}
    a, b = np.delete(train, t, 1), np.delete(test, t, 1)
    logit = LogisticRegression(max_iter=300).fit(one_hot(schema, train, metric, t), y)
    forest = RandomForestClassifier(200, min_samples_leaf=5, random_state=seed, n_jobs=1).fit(a, y)
    boost = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, random_state=seed).fit(a, y)
    return {
        "logistic": logit.predict_proba(one_hot(schema, test, metric, t))[:, 1],
        "forest": forest.predict_proba(b)[:, 1],
        "boosting": boost.predict_proba(b)[:, 1],
        "prevalence": prevalence,
    }


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "calibration_error": calibration_error(y, p),
    }


def cramers_v(table: np.ndarray) -> float:
    n = table.sum()
    table = table[table.sum(1) > 0][:, table.sum(0) > 0]
    k = min(table.shape) - 1
    if k < 1:
        return 0.0
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / n
    return float(np.sqrt(((table - expected) ** 2 / expected).sum() / n / k))


def fidelity(schema: Schema, real: np.ndarray, synthetic: np.ndarray, seed: int) -> dict:
    """Synthetic table against real rows that the generator did not see."""
    cols = schema.columns
    marginal = []
    for j, c in enumerate(cols):
        p = np.bincount(c.to_fine(real[:, j]), minlength=c.n_fine) / len(real)
        q = np.bincount(c.to_fine(synthetic[:, j]), minlength=c.n_fine) / len(synthetic)
        marginal.append(0.5 * np.abs(p - q).sum())
    r = [c.to_coarse(real[:, j]) for j, c in enumerate(cols)]
    s = [c.to_coarse(synthetic[:, j]) for j, c in enumerate(cols)]
    pair = [
        abs(cramers_v(two_way(r[i], r[j], cols[i].n_coarse, cols[j].n_coarse))
            - cramers_v(two_way(s[i], s[j], cols[i].n_coarse, cols[j].n_coarse)))
        for i in range(len(cols)) for j in range(i + 1, len(cols))
    ]
    m = min(len(real), len(synthetic), 5000)
    x = np.vstack([real[:m], synthetic[:m]])
    y = np.repeat([0, 1], m)
    folds = StratifiedKFold(3, shuffle=True, random_state=seed)
    model = HistGradientBoostingClassifier(max_iter=60, random_state=seed)
    p = cross_val_predict(model, x, y, cv=folds, method="predict_proba")[:, 1]
    return {
        "marginal_tv": float(np.mean(marginal)),
        "association_error": float(np.mean(pair)),
        "detection_auc": float(roc_auc_score(y, p)),
    }


def attribute_inference(schema: Schema, train: np.ndarray, records: np.ndarray,
                        member: np.ndarray, seed: int) -> dict:
    """Accuracy at guessing the sensitive column, for members and for non-members."""
    s = schema.index(schema.sensitive)
    y = train[:, s].astype(int)
    truth = records[:, s].astype(int)
    model = RandomForestClassifier(100, min_samples_leaf=2, random_state=seed, n_jobs=1)
    hit = model.fit(np.delete(train, s, 1), y).predict(np.delete(records, s, 1)) == truth
    majority = truth == np.bincount(y).argmax()
    return {
        "accuracy_members": float(hit[member].mean()),
        "accuracy_non_members": float(hit[~member].mean()),
        "accuracy_majority_guess": float(majority[~member].mean()),
    }
