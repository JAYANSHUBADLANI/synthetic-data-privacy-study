"""Run every cell of the grid. Finished cells are kept and skipped on the next start.

Usage: python scripts/run_grid.py [--workers N] [--only CONFIGURATION] [--out NAME]
"""
import argparse
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from joblib import Parallel, delayed

from synthpriv.grid import Bench, Cell, cells, load_config, load_table, run_fit, run_reference
from synthpriv.paths import CACHE

_BENCH = {}


def bench(configuration, cfg):
    if configuration not in _BENCH:
        _BENCH.clear()
        table, schema = load_table(cfg["configurations"][configuration]["dataset"])
        _BENCH[configuration] = Bench(configuration, cfg, table, schema)
    return _BENCH[configuration]


def work(cell, fit, cfg):
    b = bench(cell.configuration, cfg)
    return run_reference(b, fit) if cell.role == "reference" else run_fit(b, cell, fit)


def save(path, results):
    pack = {}
    if "features" in results[0]:
        pack["features"] = np.stack([r["features"] for r in results])
    if "boosting" in results[0]:
        pack["boosting"] = np.stack([r["boosting"] for r in results if "boosting" in r])
    if "row" in results[0]:
        names = sorted({k for r in results for k in r["row"]})
        pack["names"] = np.array(names)
        pack["rows"] = np.array([[r["row"].get(k, np.nan) for k in names] for r in results])
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **pack)
    tmp.rename(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 3))
    ap.add_argument("--only")
    ap.add_argument("--out", default="grid", help="folder under data/cache")
    args = ap.parse_args()
    cfg = load_config()
    out = CACHE / args.out
    out.mkdir(parents=True, exist_ok=True)
    todo = cells(cfg) + [Cell(c, "real", None, cfg["utility_fits"], "reference") for c in cfg["configurations"]]
    if args.only:
        todo = [c for c in todo if c.configuration == args.only]
    todo.sort(key=lambda c: c.configuration)
    path = {c: out / f"{c.name}__{c.key(cfg)}.npz" for c in todo}
    left = [c for c in todo if not path[c].exists()]
    print(f"{len(todo) - len(left)} cells done, {len(left)} to run", flush=True)
    began = time.time()
    with Parallel(n_jobs=args.workers, inner_max_num_threads=1) as pool:
        for i, c in enumerate(left, 1):
            save(path[c], pool(delayed(work)(c, f, cfg) for f in range(c.fits)))
            print(f"[{i}/{len(left)}] {c.name}  {(time.time() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
