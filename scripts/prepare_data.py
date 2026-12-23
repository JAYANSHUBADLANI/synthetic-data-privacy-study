"""Filter and encode both tables, and record the row counts at each step."""
import numpy as np
import pandas as pd

from synthpriv.data import load_acs, load_uci
from synthpriv.grid import load_config
from synthpriv.paths import PROCESSED, RAW, RESULTS


def main():
    seed = load_config()["seed"]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for name, load in (("acs", load_acs), ("uci", load_uci)):
        x, schema, profile = load(RAW, seed)
        np.save(PROCESSED / f"{name}.npy", x)
        share = x[:, schema.index(schema.target)].mean()
        rows += profile + [(name, "share with target 1", round(float(share), 4))]
    table = pd.DataFrame(rows, columns=["dataset", "step", "value"])
    table.to_csv(RESULTS / "data_profile.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
