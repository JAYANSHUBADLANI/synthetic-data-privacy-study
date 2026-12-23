# Synthetic data and privacy, measured on real records

Synthetic data is often offered as a safe way to share a sensitive table. This study tests that on
real person-level records. Six generators are fitted on US Census survey rows and on credit card
customers. Each synthetic table is then used to train a model, and attacked to find out who was in the
real table behind it.

**What came out.** The synthetic tables that worked best also gave away the most. Sequential CART
reached a PR AUC of 0.804 on the Census table against 0.823 for real training rows, with an attack
advantage of 0.408 (0 is a coin flip, 1 is certainty). Distance checks, a common way to argue that a
synthetic table is safe, missed this kind of leak: a Chow-Liu tree looked safer than real data by
distance and still had an advantage of 0.394. Differential privacy brought the advantage down to 0.022
at epsilon 1, and PR AUC fell to 0.559.

## Main results

Generators are fitted on 10,000 rows. Attack advantage is `2 * (AUC - 0.5)` over 64 fits and 20,000
records. PR AUC is gradient boosting trained on the synthetic table and scored on real test rows
(20,000 Census, 5,000 credit card), over 10 fits. Brackets are 95% bootstrap intervals.

| Synthetic table from | Census PR AUC | Census attack advantage | Credit PR AUC | Credit attack advantage |
|---|---|---|---|---|
| Real training rows | 0.823 (0.814 to 0.831) |  | 0.558 (0.530 to 0.586) |  |
| Independent marginals | 0.380 (0.364 to 0.396) | 0.122 (0.118 to 0.125) | 0.237 (0.222 to 0.253) | 0.072 (0.069 to 0.076) |
| Gaussian copula | 0.739 (0.729 to 0.749) | 0.123 (0.119 to 0.127) | 0.403 (0.378 to 0.430) | 0.069 (0.065 to 0.072) |
| Chow-Liu tree | 0.743 (0.732 to 0.754) | 0.394 (0.390 to 0.398) | 0.497 (0.470 to 0.528) | 0.092 (0.088 to 0.095) |
| Sequential CART | 0.804 (0.796 to 0.812) | 0.408 (0.404 to 0.411) | 0.537 (0.509 to 0.566) | 0.241 (0.237 to 0.244) |
| Private marginals, epsilon 1 | 0.387 (0.370 to 0.404) | 0.032 (0.028 to 0.035) | 0.229 (0.215 to 0.247) | 0.037 (0.033 to 0.040) |
| Private tree, epsilon 1 | 0.559 (0.510 to 0.608) | 0.022 (0.018 to 0.025) | 0.303 (0.248 to 0.371) | 0.017 (0.014 to 0.021) |
| Private tree, epsilon 8 | 0.676 (0.652 to 0.701) | 0.081 (0.077 to 0.085) | 0.491 (0.459 to 0.523) | 0.056 (0.052 to 0.059) |

A model that knows nothing scores a PR AUC of 0.394 on the Census test rows and 0.230 on the credit
card test rows, so the two PR AUC columns should not be compared with each other. All 16 settings are
in [docs/results.md](docs/results.md).

![Usefulness against leakage for every setting](figures/utility_against_leakage.png)

## Three claims, fixed before the full run

The claims and their decision rules were written in [docs/preregistration.md](docs/preregistration.md)
before any attack was run on real data.

**1. Distance metrics do not stand in for an attack: holds.** Across 14 settings, the rank correlation
between distance to closest record and attack advantage was 0.51 on the Census table and 0.36 on the
credit card table. The bar for "distance is good enough" was 0.8. The nearest neighbour distance ratio
gave 0.59 and 0.39.

**2. Privacy and utility do not always trade off: fails.** No non-private generator beat another on both
counts with both intervals clear of zero. The closest case was the copula against independent marginals
on the credit card table: much higher PR AUC, and an advantage lower by 0.0035 (95% interval from 0.0069
lower to 0.0002 higher).

**3. Harm under differential privacy is uneven: mostly not supported.**

- *Utility loss is larger for the smallest groups: fails on both tables.* On the credit card table the
  smallest groups lost less than the largest one. The Census interval includes zero.
- *Rare records are easier to find: mixed.* On the Census table, records holding a rare category had an
  advantage 0.009 higher (0.004 to 0.014). On the credit card table the difference was -0.002 (-0.027 to
  0.023), and with only 116 rare records that interval is too wide to settle it.

## Two findings outside the claims

These were not planned, so they need a fresh test before anyone leans on them.

- **Without noise, rare records are far more exposed.** Under independent marginals on the Census table,
  records with a rare category had an advantage of 0.257 against 0.093 for the rest. For the private tree
  at epsilon 1 the two were 0.023 and 0.022.
- **CART leaks less with bigger leaves, at little cost.** Raising the minimum leaf from 5 to 100 rows on
  the Census table took the advantage from 0.405 to 0.210, and PR AUC from 0.804 to 0.783 (32 fits).

![Attack advantage for rare and other records](figures/rare_records.png)

## Data

| Table | Source | Rows used | Terms |
|---|---|---|---|
| American Community Survey person records, California and Texas, 2018 one-year file | [US Census Bureau](https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/) | 194,513, one person per household | Public use file from a US federal agency |
| Default of Credit Card Clients | [UCI 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), Yeh (2009) | 29,965 after removing 35 repeated rows | CC BY 4.0 |

The Census target is income above 50,000 dollars, with the filter of the ACSIncome task
([Ding et al., 2021](https://arxiv.org/abs/2108.04884)). The credit card target is default in the next
month.

The Census Bureau already protects this file before release. The study measures how much of a given
input table leaks into its synthetic copy. Nobody is identified and nothing is linked to an outside
source. No real or synthetic rows are stored in this repository, only aggregate results.

## How to run it

Python 3.11 or later. The download is about 120 MB. No GPU is needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

The tests use small simulated tables and need no download. The study itself:

```bash
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/run_grid.py
python scripts/analyse.py
python scripts/leaf_sensitivity.py
python scripts/make_figures.py
```

`run_grid.py` took 78 minutes with 7 worker processes on a 10-core laptop and picks up where it
stopped. `analyse.py` took 7 to 14 minutes. A second run into another folder checks that results
repeat:

```bash
python scripts/run_grid.py --out repeat
python scripts/check_repeat.py grid repeat
```

In the second run all 91 cells came out identical, array for array
(`results/repeat_digests.csv`). Both runs were on the same machine with the package
versions in `requirements-lock.txt`.

## Where things are

| Path | Contents |
|---|---|
| `src/synthpriv/` | Generators, privacy accounting, attacks, metrics |
| `scripts/` | The steps above |
| `config/study.yaml` | Every size, seed and epsilon |
| `results/` | Result tables behind every number here |
| [docs/method.md](docs/method.md) | Generators, privacy accounting, attacks, intervals |
| [docs/threat_model.md](docs/threat_model.md) | What the attacker knows and wants |
| [docs/results.md](docs/results.md) | Full tables and all claim outcomes |
| [docs/limitations.md](docs/limitations.md) | What this study cannot say |

## Limits

One attack family on two tables, with basic private generators and no deep ones. A low advantage bounds
this attack and does not prove a table safe. The attacker is assumed to know the generator and to hold
similar data, which is a strong attacker. More in [docs/limitations.md](docs/limitations.md).

## Licence

Code is under the MIT licence. The data keeps its own terms.
