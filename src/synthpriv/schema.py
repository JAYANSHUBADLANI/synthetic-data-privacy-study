"""Column definitions fixed in advance.

Every domain, bin edge and coarse group below comes from a published codebook or is a constant chosen
before the tables were summarised. The private generators depend on that: a domain read from the data
would leak before any noise is added.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Column:
    """One column.

    ``kind`` is ``"num"`` or ``"cat"``. Categorical values are stored as positions in ``values``.
    ``fine`` holds numeric bin edges for one-way counts. ``coarse`` maps a fine bin (or a category
    position) to the smaller group used in two-way counts.
    """

    name: str
    kind: str
    values: tuple = ()
    fine: tuple = ()
    coarse: tuple = ()

    @property
    def n_fine(self) -> int:
        return len(self.values) if self.kind == "cat" else len(self.fine) - 1

    @property
    def n_coarse(self) -> int:
        return max(self.coarse) + 1

    def to_fine(self, x: np.ndarray) -> np.ndarray:
        """Map stored values to fine bins, clipping numerics to the declared range."""
        if self.kind == "cat":
            return x.astype(np.int64)
        edges = np.asarray(self.fine, dtype=float)
        return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, self.n_fine - 1)

    def to_coarse(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.coarse)[self.to_fine(x)]


@dataclass(frozen=True)
class Schema:
    columns: tuple
    target: str
    sensitive: str
    subgroup: str

    @property
    def names(self) -> list:
        return [c.name for c in self.columns]

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def num_idx(self) -> list:
        return [i for i, c in enumerate(self.columns) if c.kind == "num"]

    @property
    def cat_idx(self) -> list:
        return [i for i, c in enumerate(self.columns) if c.kind == "cat"]


def cat(name: str, values, coarse=None) -> Column:
    values = tuple(values)
    return Column(name, "cat", values=values, coarse=tuple(coarse if coarse is not None else range(len(values))))


def num(name: str, fine, coarse_edges) -> Column:
    """Numeric column whose coarse edges are a subset of its fine edges."""
    fine = tuple(float(v) for v in fine)
    starts = np.asarray(fine[:-1])
    coarse = np.searchsorted(np.asarray(coarse_edges, dtype=float), starts, side="right") - 1
    return Column(name, "num", fine=fine, coarse=tuple(int(v) for v in coarse))


def _codes(dictionary, variable: str) -> list:
    """Codes and labels of a categorical variable in the Census data dictionary."""
    out = []
    with open(dictionary, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.reader(fh):
            if len(row) >= 7 and row[0] == "VAL" and row[1] == variable and not row[4].startswith("b"):
                out.append((int(row[4]), row[6]))
    return sorted(out)


def _birthplace_group(code: int) -> int:
    """Broad region from the published code ranges (states, territories, then continents)."""
    limits = (60, 100, 200, 300, 400, 500)
    return int(np.searchsorted(limits, code, side="right"))


def acs_schema(dictionary) -> Schema:
    occ = _codes(dictionary, "OCCP")
    prefixes = list(dict.fromkeys(label.split("-")[0] for _, label in occ))
    pob = _codes(dictionary, "POBP")
    raw_groups = [_birthplace_group(c) for c, _ in pob]
    used = sorted(set(raw_groups))
    schl = [c for c, _ in _codes(dictionary, "SCHL")]
    schl_group = [0 if c <= 15 else 1 if c <= 17 else 2 if c <= 19 else c - 17 for c in schl]
    relp = [c for c, _ in _codes(dictionary, "RELP")]
    columns = (
        num("AGEP", range(17, 101), [17, 25, 30, 35, 40, 45, 50, 55, 60, 65, 75]),
        cat("COW", [c for c, _ in _codes(dictionary, "COW")]),
        cat("SCHL", schl, schl_group),
        cat("MAR", [c for c, _ in _codes(dictionary, "MAR")]),
        cat("OCCP", [c for c, _ in occ], [prefixes.index(l.split("-")[0]) for _, l in occ]),
        cat("POBP", [c for c, _ in pob], [used.index(g) for g in raw_groups]),
        cat("RELP", relp),
        num("WKHP", range(1, 101), [1, 10, 20, 30, 35, 40, 41, 46, 51, 61]),
        cat("SEX", (1, 2)),
        cat("RAC1P", [c for c, _ in _codes(dictionary, "RAC1P")]),
        cat("TARGET", (0, 1)),
    )
    return Schema(columns, target="TARGET", sensitive="RAC1P", subgroup="RAC1P")


# Amount bounds are round constants in New Taiwan dollars. Values outside are clipped, but only
# inside the private generators and their no-noise twins.
_BILL = [-100_000, -10_000, -1_000, 0, 1, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 30_000, 50_000,
         75_000, 100_000, 150_000, 200_000, 300_000, 500_000, 1_000_000]
_BILL_COARSE = [-100_000, 0, 1, 1_000, 5_000, 20_000, 50_000, 100_000, 200_000]
_PAID = [0, 1, 250, 500, 1_000, 1_500, 2_000, 3_000, 5_000, 7_500, 10_000, 20_000, 50_000, 100_000,
         1_000_000]
_PAID_COARSE = [0, 1, 1_000, 2_000, 5_000, 10_000, 50_000]


def uci_schema() -> Schema:
    status = [f"PAY_{i}" for i in (0, 2, 3, 4, 5, 6)]
    columns = (
        num("LIMIT_BAL", range(0, 1_000_001, 10_000), [0, 50_000, 100_000, 150_000, 200_000, 300_000, 500_000]),
        cat("SEX", (1, 2)),
        cat("EDUCATION", range(7)),
        cat("MARRIAGE", range(4)),
        num("AGE", range(18, 101), [18, 25, 30, 35, 40, 45, 50, 60]),
        *(cat(s, range(-2, 10)) for s in status),
        *(num(f"BILL_AMT{i}", _BILL, _BILL_COARSE) for i in range(1, 7)),
        *(num(f"PAY_AMT{i}", _PAID, _PAID_COARSE) for i in range(1, 7)),
        cat("TARGET", (0, 1)),
    )
    return Schema(columns, target="TARGET", sensitive="MARRIAGE", subgroup="EDUCATION")
