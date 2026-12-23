"""Compare two runs of the grid cell by cell and write the digests.

Usage: python scripts/check_repeat.py FIRST SECOND   (folder names under data/cache)
"""
import argparse
import hashlib

import numpy as np
import pandas as pd

from synthpriv.paths import CACHE, RESULTS


def digest(path) -> str:
    """SHA-256 over the stored arrays. File bytes would also hold the time of writing."""
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in sorted(z.files):
            h.update(k.encode() + str(z[k].dtype).encode() + str(z[k].shape).encode() + z[k].tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first")
    ap.add_argument("second")
    args = ap.parse_args()
    a, b = ({p.stem.rsplit("__", 1)[0]: digest(p) for p in sorted((CACHE / d).glob("*.npz"))}
            for d in (args.first, args.second))
    if a.keys() != b.keys():
        raise SystemExit(f"The runs hold different cells: {sorted(a.keys() ^ b.keys())}")
    table = pd.DataFrame({"cell": list(a), "first": list(a.values()), "second": [b[k] for k in a]})
    table["same"] = table["first"] == table["second"]
    table.to_csv(RESULTS / "repeat_digests.csv", index=False)
    print(f"{table['same'].sum()} of {len(table)} cells identical")
    raise SystemExit(0 if table["same"].all() else 1)


if __name__ == "__main__":
    main()
