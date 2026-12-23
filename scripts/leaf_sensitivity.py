"""How the minimum leaf size of sequential CART moves utility and leakage.

Usage: python scripts/leaf_sensitivity.py [--workers N]
"""
import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from synthpriv.analysis import bootstrap_advantage, interval
from synthpriv.attacks import calibrated_scores, record_features, verbatim
from synthpriv.evaluate import downstream
from synthpriv.generators import SequentialCart
from synthpriv.grid import Bench, load_config, load_table
from synthpriv.paths import RESULTS

LEAVES = (2, 5, 20, 100)
FITS = 32
_BENCH = {}


def one_fit(configuration, leaf, fit, cfg):
    if configuration not in _BENCH:
        _BENCH.clear()
        table, schema = load_table(cfg["configurations"][configuration]["dataset"])
        _BENCH[configuration] = Bench(configuration, cfg, table, schema)
    b = _BENCH[configuration]
    mask = b.members(fit)
    seen = mask[: len(b.records)]
    rng = np.random.default_rng(b.seed(3, fit, leaf))
    synthetic = SequentialCart(b.schema, leaf).fit(b.splits.pool[mask], rng).sample(int(mask.sum()), rng)
    copied = verbatim(b.records, synthetic)
    ap = np.nan
    if fit < cfg["utility_fits"]:
        y = b.splits.test[:, b.schema.index(b.schema.target)].astype(int)
        ap = average_precision_score(y, downstream(b.schema, b.metric, synthetic, b.splits.test, fit)["boosting"])
    return (record_features(b.schema, b.metric, b.records, b.records_t, synthetic), seen,
            ap, copied[seen].mean(), copied[~seen].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    args = ap.parse_args()
    cfg = load_config()
    todo = [(c, leaf, f) for c in cfg["main"] for leaf in LEAVES for f in range(FITS)]
    done = dict(zip(todo, Parallel(n_jobs=args.workers, inner_max_num_threads=1)(
        delayed(one_fit)(*t, cfg) for t in todo)))

    def summarise(c, leaf):
        runs = [done[c, leaf, f] for f in range(FITS)]
        features, members = np.stack([r[0] for r in runs]), np.stack([r[1] for r in runs])
        score = np.stack([calibrated_scores(features[f], features, members, f) for f in range(FITS)])
        est, d = bootstrap_advantage(score, members, cfg["bootstrap"], cfg["seed"])
        lo, hi = interval(d)
        return {"configuration": c, "min_leaf": leaf, "fits": FITS, "pr_auc": np.nanmean([r[2] for r in runs]),
                "advantage": est, "advantage_low": lo, "advantage_high": hi,
                "verbatim_members": np.mean([r[3] for r in runs]),
                "verbatim_non_members": np.mean([r[4] for r in runs])}

    rows = Parallel(n_jobs=args.workers, inner_max_num_threads=1)(
        delayed(summarise)(c, leaf) for c in cfg["main"] for leaf in LEAVES)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "leaf_sensitivity.csv", index=False, float_format="%.6f")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
