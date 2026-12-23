"""Reading, filtering, encoding and splitting the two source tables."""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .schema import Schema, acs_schema, uci_schema

ACS_FILES = {"csv_pca.zip": "psam_p06.csv", "csv_ptx.zip": "psam_p48.csv"}
ACS_COLUMNS = ["SERIALNO", "PWGTP", "AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP",
               "SEX", "RAC1P", "PINCP"]


def acs_filter(df: pd.DataFrame) -> pd.DataFrame:
    """The ACSIncome population: over 16, income above 100 dollars, working, positive weight."""
    return df[(df["AGEP"] > 16) & (df["PINCP"] > 100) & (df["WKHP"] > 0) & (df["PWGTP"] >= 1)]


def one_per_household(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Keep one person per SERIALNO, chosen uniformly at random."""
    shuffled = df.iloc[rng.permutation(len(df))]
    return shuffled.drop_duplicates("SERIALNO")


def encode(df: pd.DataFrame, schema: Schema) -> np.ndarray:
    """Float matrix in schema order, categoricals as positions in their declared domain."""
    out = np.empty((len(df), len(schema.columns)), dtype=np.float64)
    for j, col in enumerate(schema.columns):
        x = df[col.name].to_numpy(dtype=float)
        if np.isnan(x).any():
            raise ValueError(f"missing values in {col.name}")
        if col.kind == "cat":
            values = np.asarray(col.values, dtype=float)
            pos = np.clip(np.searchsorted(values, x), 0, len(values) - 1)
            if (values[pos] != x).any():
                raise ValueError(f"value outside the declared domain in {col.name}")
            x = pos
        out[:, j] = x
    return out


def load_acs(raw, seed: int):
    profile = []
    parts = []
    for archive, member in ACS_FILES.items():
        with zipfile.ZipFile(raw / archive) as z, z.open(member) as fh:
            parts.append(pd.read_csv(fh, usecols=ACS_COLUMNS, dtype={"SERIALNO": str}))
        profile.append(("acs", f"read {member}", len(parts[-1])))
    df = acs_filter(pd.concat(parts, ignore_index=True))
    profile.append(("acs", "ACSIncome filter", len(df)))
    df = one_per_household(df, np.random.default_rng(seed))
    profile.append(("acs", "one person per household", len(df)))
    df = df.assign(TARGET=(df["PINCP"] > 50_000).astype(int))
    schema = acs_schema(raw / "PUMS_Data_Dictionary_2018.csv")
    return encode(df, schema), schema, profile


def load_uci(raw, seed: int):
    with zipfile.ZipFile(raw / "uci_credit_default.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".xls"))
        df = pd.read_excel(io.BytesIO(z.read(name)), header=1, engine="xlrd")
    profile = [("uci", "read", len(df))]
    df = df.drop(columns="ID").rename(columns={"default payment next month": "TARGET"})
    profile.append(("uci", "rows that repeat an earlier row", int(df.duplicated().sum())))
    df = df.drop_duplicates()
    profile.append(("uci", "after removing repeats", len(df)))
    schema = uci_schema()
    x = encode(df, schema)
    return x[np.random.default_rng(seed).permutation(len(x))], schema, profile


@dataclass(frozen=True)
class Splits:
    pool: np.ndarray
    test: np.ndarray
    null: np.ndarray


def make_splits(x: np.ndarray, pool: int, test: int, null: int, reserve: int) -> Splits:
    """Slice an already shuffled table. ``reserve`` is the null size held back for the dataset."""
    if pool + test + reserve > len(x):
        raise ValueError(f"need {pool + test + reserve} rows, table has {len(x)}")
    return Splits(pool=x[test + reserve: test + reserve + pool], test=x[:test], null=x[test: test + null])


def member_mask(n_pool: int, seed_parts) -> np.ndarray:
    """A random half of the pool, the same for every generator at a given fit number."""
    rng = np.random.default_rng(seed_parts)
    mask = np.zeros(n_pool, dtype=bool)
    mask[rng.permutation(n_pool)[: n_pool // 2]] = True
    return mask
