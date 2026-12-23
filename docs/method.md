# Method

## Tables

**Census.** American Community Survey public use person records for California and Texas, 2018
one-year file. The filter and target follow the ACSIncome task of Ding et al. (2021): over 16, some
usual weekly hours, income above 100 dollars, target income above 50,000 dollars. One person is kept
per household, chosen at random, because relatives share many values and could land on opposite sides
of the member boundary. Survey weights are ignored, so results describe this table and not the
population.

**Credit card.** Default of Credit Card Clients (UCI 350), 30,000 customers of a bank in Taiwan. 35
rows repeat an earlier row exactly and are dropped, since a copy across the member boundary would
make its label wrong. Undocumented `EDUCATION` and `MARRIAGE` codes are kept as they are.

Row counts after each step are in `results/data_profile.csv`.

## Members and non-members

A test table and a null table are set aside. The rest is the pool. For each fit a random half of the
pool trains the generator (members) and the other half does not (non-members). Both halves come from
the same draw, so an attack cannot win by spotting a population difference.

| Configuration | Pool | Fitted rows | Fits | Records attacked |
|---|---|---|---|---|
| `acs_small` | 4,000 | 2,000 | 64 | 4,000 |
| `acs_main` | 20,000 | 10,000 | 64 | 20,000 |
| `acs_large` | 80,000 | 40,000 | 32 | 20,000 |
| `uci_small` | 4,000 | 2,000 | 64 | 4,000 |
| `uci_main` | 20,000 | 10,000 | 64 | 20,000 |

Each synthetic table has as many rows as the generator was fitted on. At a given fit number every
generator sees the same members, so comparisons between generators are paired.

## Generators

| Name | How it works |
|---|---|
| Independent marginals | Each column resampled on its own |
| Gaussian copula | Normal scores with random tie breaking, a correlation matrix, then back to observed values. Categories are ordered by code, which imposes an order that unordered categories do not have |
| Chow-Liu tree | Maximum mutual information tree over columns, numerics cut at 20 quantiles. A child value is copied from a random training row in the parent's bin |
| Sequential CART | Each column predicted from the earlier ones by a decision tree with at least 5 rows per leaf, sampled from the leaf. Occupation and birthplace, with hundreds of codes, are split on code order |
| Private marginals | One-way counts with Gaussian noise |
| Private tree | Tree chosen with the exponential mechanism, then noisy one-way and two-way counts |

## Privacy accounting

- **Neighbours**: two tables that differ by replacing one row. The number of rows is public.
- **Domains**: categories come from the Census data dictionary or the UCI documentation. Numeric bins
  are constants in `src/synthpriv/schema.py`. Nothing is read from the data.
- **Composition**: budgets are added up in zero-concentrated differential privacy (rho) and converted
  once with `epsilon = rho + 2 * sqrt(rho * ln(1 / delta))`, at delta 0.00001.
- **Counts**: replacing a row moves two cells by one in each table, so `k` tables have L2 sensitivity
  `sqrt(2k)` and get Gaussian noise with `sigma = sensitivity / sqrt(2 * rho)`.
- **Tree choice**: each edge uses the exponential mechanism on mutual information over coarse bins,
  with the PrivBayes sensitivity bound. An epsilon-DP step costs `epsilon^2 / 8` in rho.
- **Split**: a third of rho each for the edges, the one-way tables and the two-way tables.
- **Clean-up**: noisy tables are projected onto non-negative counts with the known total. This is
  post-processing and costs nothing.

Both private generators use the same accounting, so equal epsilon means the same guarantee. Each has a
twin with the same bins and no noise, which separates the cost of binning from the cost of privacy.

## Attacks

**Membership inference (primary).** Each record is described by four numbers from a released table:
distance to its nearest synthetic row, mean distance to the nearest five, and how often its values
occur singly and in pairs. For each record, the shadow fits give the typical numbers with and without
that record in training. A likelihood-ratio score compares the released table with the two. Shifts for
single records are estimated from about 32 fits a side and are shrunk towards the average shift.

Each of the 64 fits is the target once while the other 63 are its shadows.

**Distance only.** Nearest distance with no shadow calibration.

**Attribute inference.** A random forest trained on the synthetic table guesses race (ACS) or marital
status (UCI) from the other columns. A model can guess well for everyone because the pattern exists in
the population. Only the gap between members and non-members is a leak.

**Verbatim copies.** Share of real records that appear exactly in the synthetic table, for members and
non-members, and among records that are unique in the pool.

**Distance.** Numeric values become their position in the distribution of the test table, which no
generator sees. A categorical column adds 0 for a match and 1 for a mismatch. The distance is the
average over columns.

## Intervals

Each interval comes from 1,000 bootstrap draws that resample records and fits together. The 64 fits
draw on one pool, so the intervals describe other fits and records of this kind, not other
populations.
