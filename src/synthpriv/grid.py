"""Grid of cells and the work done for one fit."""
from __future__ import annotations

import hashlib
import json
import math
import zlib
from dataclasses import asdict, dataclass

import numpy as np
import yaml

from . import attacks, evaluate
from .data import Splits, make_splits, member_mask
from .distance import MixedDistance, dcr_nndr
from .generators import ChowLiuTree, CopyTraining, GaussianCopula, IndependentMarginals, SequentialCart
from .paths import CONFIG, PROCESSED, RAW
from .private import PrivateMarginals, PrivateTree
from .schema import acs_schema, uci_schema

PLAIN = {
    "marginals": IndependentMarginals,
    "copula": GaussianCopula,
    "tree": ChowLiuTree,
    "cart": SequentialCart,
}
PRIVATE = {"private_marginals": PrivateMarginals, "private_tree": PrivateTree}


@dataclass(frozen=True)
class Cell:
    configuration: str
    generator: str
    epsilon: float | None
    fits: int
    role: str  # "main", "null" or "control"

    @property
    def setting(self) -> str:
        if self.epsilon is None:
            return self.generator
        return f"{self.generator}_{'no_noise' if math.isinf(self.epsilon) else f'eps{self.epsilon:g}'}"

    @property
    def name(self) -> str:
        return f"{self.role}__{self.configuration}__{self.setting}"

    def key(self, config: dict) -> str:
        text = json.dumps([asdict(self), config], sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def cells(cfg: dict) -> list:
    out = []
    for conf in cfg["configurations"]:
        fits = cfg["fits_large"] if conf == "acs_large" else cfg["fits"]
        settings = [(g, None) for g in PLAIN]
        if conf in cfg["main"]:
            settings += [(g, float(e)) for g in PRIVATE for e in [*cfg["epsilons"], math.inf]]
        out += [Cell(conf, g, e, fits, "main") for g, e in settings]
        if cfg["configurations"][conf]["null_rows"]:
            out += [Cell(conf, g, e, cfg["null_fits"], "null") for g, e in settings]
        if conf in cfg["main"]:
            out.append(Cell(conf, "copy", None, cfg["control_fits"], "control"))
    return out


def make_generator(cell: Cell, schema, cfg: dict):
    if cell.generator == "copy":
        return CopyTraining(schema)
    if cell.generator in PLAIN:
        return PLAIN[cell.generator](schema)
    return PRIVATE[cell.generator](schema, cell.epsilon, cfg["delta"])


def load_table(dataset: str):
    schema = acs_schema(RAW / "PUMS_Data_Dictionary_2018.csv") if dataset == "acs" else uci_schema()
    return np.load(PROCESSED / f"{dataset}.npy"), schema


class Bench:
    """Everything shared by the fits of one configuration."""

    def __init__(self, configuration: str, cfg: dict, table: np.ndarray, schema):
        spec = cfg["configurations"][configuration]
        data = cfg["datasets"][spec["dataset"]]
        self.configuration, self.cfg, self.schema = configuration, cfg, schema
        self.splits: Splits = make_splits(table, spec["pool"], data["test"], spec["null_rows"], data["reserve"])
        self.metric = MixedDistance(schema, self.splits.test)
        self.records = self.splits.pool[: cfg["attack_records"]]
        self.records_t = self.metric.transform(self.records)

    def seed(self, *parts) -> list:
        return [self.cfg["seed"], zlib.crc32(self.configuration.encode()), *parts]

    def members(self, fit: int) -> np.ndarray:
        return member_mask(len(self.splits.pool), self.seed(1, fit))

    def synthesise(self, cell: Cell, fit: int):
        mask = self.members(fit)
        train = self.splits.null if cell.role == "null" else self.splits.pool[mask]
        rng = np.random.default_rng(self.seed(2, fit, zlib.crc32(cell.name.encode())))
        model = make_generator(cell, self.schema, self.cfg).fit(train, rng)
        return train, mask, model.sample(len(train), rng)


def run_fit(bench: Bench, cell: Cell, fit: int) -> dict:
    """Fit one generator, sample once and measure everything that needs the synthetic rows."""
    cfg, schema, metric = bench.cfg, bench.schema, bench.metric
    train, mask, synthetic = bench.synthesise(cell, fit)
    out = {"features": attacks.record_features(schema, metric, bench.records, bench.records_t, synthetic)}
    if cell.role != "main":
        return out
    seen = mask[: len(bench.records)]
    copied = attacks.verbatim(bench.records, synthetic)
    _, inverse, count = np.unique(bench.records, axis=0, return_inverse=True, return_counts=True)
    unique = count[inverse.ravel()] == 1
    q = metric.transform(synthetic[: cfg["dcr_queries"]])
    dcr, nndr, zero = dcr_nndr(metric, q, metric.transform(train))
    row = {
        "dcr": dcr, "nndr": nndr, "dcr_zero_share": zero,
        "verbatim_members": copied[seen].mean(), "verbatim_non_members": copied[~seen].mean(),
        "verbatim_members_unique": copied[seen & unique].mean(),
        "verbatim_non_members_unique": copied[~seen & unique].mean(),
    }
    if fit < cfg["utility_fits"]:
        t = schema.index(schema.target)
        y = bench.splits.test[:, t].astype(int)
        p = evaluate.downstream(schema, metric, synthetic, bench.splits.test, fit)
        row |= {f"{m}__{k}": v for m, pm in p.items() for k, v in evaluate.scores(y, pm).items()}
        row |= evaluate.fidelity(schema, bench.splits.pool[~mask], synthetic, fit)
        row |= evaluate.attribute_inference(schema, synthetic, bench.records, seen, fit)
        out["boosting"] = p["boosting"].astype(np.float32)
    out["row"] = {k: float(v) for k, v in row.items()}
    return out


def run_reference(bench: Bench, fit: int) -> dict:
    """The same measurements with the real member half in place of a synthetic table."""
    cfg, schema, metric = bench.cfg, bench.schema, bench.metric
    mask = bench.members(fit)
    train, other = bench.splits.pool[mask], bench.splits.pool[~mask]
    dcr, nndr, zero = dcr_nndr(metric, metric.transform(other[: cfg["dcr_queries"]]), metric.transform(train))
    row = {"dcr": dcr, "nndr": nndr, "dcr_zero_share": zero}
    y = bench.splits.test[:, schema.index(schema.target)].astype(int)
    p = evaluate.downstream(schema, metric, train, bench.splits.test, fit)
    row |= {f"{m}__{k}": v for m, pm in p.items() for k, v in evaluate.scores(y, pm).items()}
    row |= evaluate.fidelity(schema, other, train, fit)
    row |= evaluate.attribute_inference(schema, train, bench.records, mask[: len(bench.records)], fit)
    return {"row": {k: float(v) for k, v in row.items()}, "boosting": p["boosting"].astype(np.float32)}
