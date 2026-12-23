import numpy as np
import pytest

from synthpriv.distance import MixedDistance
from synthpriv.schema import Schema, cat, num


@pytest.fixture(scope="session")
def schema():
    return Schema(
        (
            num("age", range(18, 91), [18, 30, 45, 60]),
            cat("job", range(40), [i // 8 for i in range(40)]),
            cat("group", range(4)),
            num("pay", [0, 1, 100, 500, 1000, 5000, 100000], [0, 100, 1000]),
            cat("y", (0, 1)),
        ),
        target="y", sensitive="group", subgroup="group",
    )


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 91, n)
    job = np.minimum(rng.geometric(0.12, n) - 1, 39)
    group = rng.choice(4, n, p=[0.7, 0.2, 0.08, 0.02])
    pay = np.floor(np.where(rng.random(n) < 0.2, 0, np.exp(rng.normal(5 + age / 40, 1, n))))
    y = (rng.random(n) < 1 / (1 + np.exp(3 - age / 25 - 0.5 * group))).astype(int)
    return np.column_stack([age, job, group, pay, y]).astype(float)


@pytest.fixture(scope="session")
def table():
    return simulate(1200, 0)


@pytest.fixture(scope="session")
def metric(schema):
    return MixedDistance(schema, simulate(1000, 99))
