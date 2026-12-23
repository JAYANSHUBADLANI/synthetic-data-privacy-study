# Results

All numbers come from `results/`. Brackets are 95% bootstrap intervals. DCR is distance to closest
record and NNDR the nearest neighbour distance ratio. In the first row of each table they compare real
rows with other real rows.

## Validity checks

- **Null.** 40 cells were fitted on rows outside the pool. The largest advantage in standard errors was
  1.71, below the limit of 3.23.
- **Positive control.** Releasing the training rows gave an average advantage above 0.999 on both tables.

Both passed, so the attack was used as it stood.

## Census table, 10,000 fitted rows

| Setting | PR AUC | Attack advantage | TPR at 1% FPR | Median DCR | NNDR |
|---|---|---|---|---|---|
| Real training rows | 0.823 (0.814 to 0.831) |  |  | 0.139 | 0.931 |
| Independent marginals | 0.380 (0.364 to 0.396) | 0.122 (0.118 to 0.125) | 2.3% | 0.198 | 0.950 |
| Gaussian copula | 0.739 (0.729 to 0.749) | 0.123 (0.119 to 0.127) | 2.3% | 0.192 | 0.950 |
| Chow-Liu tree | 0.743 (0.732 to 0.754) | 0.394 (0.390 to 0.398) | 8.8% | 0.170 | 0.920 |
| Sequential CART | 0.804 (0.796 to 0.812) | 0.408 (0.404 to 0.411) | 11.9% | 0.121 | 0.894 |
| Private marginals, epsilon 0.5 | 0.382 (0.371 to 0.393) | 0.018 (0.014 to 0.021) | 1.1% | 0.200 | 0.952 |
| Private marginals, epsilon 1 | 0.387 (0.370 to 0.404) | 0.032 (0.028 to 0.035) | 1.2% | 0.199 | 0.951 |
| Private marginals, epsilon 2 | 0.392 (0.380 to 0.405) | 0.052 (0.049 to 0.056) | 1.3% | 0.198 | 0.950 |
| Private marginals, epsilon 4 | 0.391 (0.377 to 0.408) | 0.077 (0.074 to 0.081) | 1.4% | 0.198 | 0.949 |
| Private marginals, epsilon 8 | 0.398 (0.381 to 0.416) | 0.098 (0.095 to 0.102) | 1.7% | 0.198 | 0.949 |
| Private marginals, no noise | 0.388 (0.375 to 0.402) | 0.121 (0.118 to 0.125) | 2.3% | 0.198 | 0.949 |
| Private tree, epsilon 0.5 | 0.532 (0.479 to 0.590) | 0.012 (0.009 to 0.016) | 1.1% | 0.195 | 0.951 |
| Private tree, epsilon 1 | 0.559 (0.510 to 0.608) | 0.022 (0.018 to 0.025) | 1.1% | 0.188 | 0.946 |
| Private tree, epsilon 2 | 0.619 (0.567 to 0.666) | 0.038 (0.034 to 0.041) | 1.2% | 0.186 | 0.942 |
| Private tree, epsilon 4 | 0.649 (0.604 to 0.681) | 0.057 (0.054 to 0.061) | 1.3% | 0.184 | 0.940 |
| Private tree, epsilon 8 | 0.676 (0.652 to 0.701) | 0.081 (0.077 to 0.085) | 1.5% | 0.184 | 0.939 |
| Private tree, no noise | 0.662 (0.642 to 0.682) | 0.124 (0.121 to 0.128) | 2.3% | 0.184 | 0.939 |

## Credit card table, 10,000 fitted rows

| Setting | PR AUC | Attack advantage | TPR at 1% FPR | Median DCR | NNDR |
|---|---|---|---|---|---|
| Real training rows | 0.558 (0.530 to 0.586) |  |  | 0.060 | 0.889 |
| Independent marginals | 0.237 (0.222 to 0.253) | 0.072 (0.069 to 0.076) | 1.5% | 0.203 | 0.964 |
| Gaussian copula | 0.403 (0.378 to 0.430) | 0.069 (0.065 to 0.072) | 1.5% | 0.141 | 0.948 |
| Chow-Liu tree | 0.497 (0.470 to 0.528) | 0.092 (0.088 to 0.095) | 1.6% | 0.100 | 0.933 |
| Sequential CART | 0.537 (0.509 to 0.566) | 0.241 (0.237 to 0.244) | 4.7% | 0.060 | 0.884 |
| Private marginals, epsilon 0.5 | 0.235 (0.220 to 0.252) | 0.021 (0.018 to 0.025) | 1.1% | 0.206 | 0.964 |
| Private marginals, epsilon 1 | 0.229 (0.215 to 0.247) | 0.037 (0.033 to 0.040) | 1.2% | 0.205 | 0.964 |
| Private marginals, epsilon 2 | 0.233 (0.217 to 0.251) | 0.051 (0.048 to 0.054) | 1.3% | 0.204 | 0.964 |
| Private marginals, epsilon 4 | 0.243 (0.228 to 0.260) | 0.062 (0.059 to 0.065) | 1.3% | 0.204 | 0.964 |
| Private marginals, epsilon 8 | 0.235 (0.219 to 0.252) | 0.068 (0.065 to 0.071) | 1.4% | 0.204 | 0.964 |
| Private marginals, no noise | 0.229 (0.214 to 0.247) | 0.071 (0.068 to 0.075) | 1.5% | 0.204 | 0.964 |
| Private tree, epsilon 0.5 | 0.308 (0.265 to 0.357) | 0.012 (0.009 to 0.015) | 1.1% | 0.167 | 0.959 |
| Private tree, epsilon 1 | 0.303 (0.248 to 0.371) | 0.017 (0.014 to 0.021) | 1.1% | 0.130 | 0.949 |
| Private tree, epsilon 2 | 0.345 (0.287 to 0.407) | 0.030 (0.026 to 0.034) | 1.2% | 0.114 | 0.942 |
| Private tree, epsilon 4 | 0.398 (0.346 to 0.447) | 0.043 (0.039 to 0.047) | 1.2% | 0.108 | 0.940 |
| Private tree, epsilon 8 | 0.491 (0.459 to 0.523) | 0.056 (0.052 to 0.059) | 1.3% | 0.105 | 0.939 |
| Private tree, no noise | 0.507 (0.480 to 0.537) | 0.071 (0.067 to 0.074) | 1.5% | 0.105 | 0.937 |

## Claim 1: distance does not stand in for an attack

| Metric | Census Spearman | Credit card Spearman | Outcome |
|---|---|---|---|
| DCR | 0.512 | 0.363 | Holds |
| NNDR | 0.587 | 0.393 | Holds |

The rule was "at or below 0.8 on both tables". On the Census table the Chow-Liu tree has a median DCR of
0.170, further away than real rows are from each other (0.139), and an advantage of 0.394.

Distance alone is also weak as an attack. For independent marginals on the Census table it gives an
advantage of 0.001. The calibrated attack, which also counts how often a record's values occur, gives
0.122.

![Distance against attack advantage](../figures/distance_against_attack.png)

## Claim 2: a generator that wins on both counts

**Fails.** Of the 12 ordered pairs with higher PR AUC on one side, none also had a clearly lower
advantage.

- Credit card, copula against independent marginals: PR AUC higher by 0.166 (0.142 to 0.189), advantage
  lower by 0.0035 (0.0069 lower to 0.0002 higher). The interval just includes zero.
- Census, copula against independent marginals: PR AUC higher by 0.359 (0.342 to 0.376), advantage higher
  by 0.0016 (0.0025 lower to 0.0057 higher).

In both cases the copula was far more useful at about the same leakage. That is not what the claim asked
for.

## Claim 3: uneven harm under the private tree

Averages over epsilon 1, 2, 4 and 8.

| Part | Census | Credit card | Outcome |
|---|---|---|---|
| 3a. Extra Brier score, smallest groups minus largest | -0.0137 (-0.0328 to 0.0047) | -0.0113 (-0.0233 to -0.0014) | Fails |
| 3b. Advantage, rare records minus the rest | 0.0092 (0.0043 to 0.0144) | -0.0020 (-0.0272 to 0.0229) | Mixed |
| 3b check, rare below 0.5% of the pool | 0.0099 (0.0060 to 0.0137) | -0.0013 (-0.0130 to 0.0110) | Mixed |

3a went the other way on the credit card table. The smallest groups have a lower share
of positives (0.209 against 0.420 for the largest group on the Census table, 0.083 against 0.253 on the
credit card table), which leaves less Brier score to lose. That may explain part of the gap and was not
tested.

This says nothing about other ways a group can be harmed, and 196 and 84 test rows are few.

3b is a small effect where it shows. It comes mostly from epsilon 4 and 8: at epsilon 1 the Census
figures are 0.023 for rare records and 0.022 for the rest, and at epsilon 8 they are 0.104 and 0.077.

![Extra Brier score by group size](../figures/subgroup_loss.png)

## Exploratory results

Nothing below was part of the claims.

**Rare records without noise.** The gap is large for every non-private generator. Census: independent
marginals 0.257 against 0.093, copula 0.254 against 0.096, Chow-Liu tree 0.603 against 0.349, CART 0.502
against 0.390.

![Rare records](../figures/rare_records.png)

**Noise or binning.** The private tree without noise has a PR AUC of 0.662 on the Census table and 0.507
on the credit card table. At epsilon 8 it has 0.676 and 0.491, so by then most of what is lost against
real data comes from the coarse bins and the tree shape and not from noise.

![Epsilon curves](../figures/epsilon_curves.png)

**Minimum leaf size of CART.** 32 fits per row, so the leaf of 5 differs slightly from the main table.

| Table | Minimum leaf | PR AUC | Attack advantage | Members copied exactly | Non-members matched exactly |
|---|---|---|---|---|---|
| Census | 2 | 0.806 | 0.505 (0.501 to 0.509) | 16.80% | 0.13% |
| Census | 5 | 0.804 | 0.405 (0.401 to 0.409) | 2.71% | 0.10% |
| Census | 20 | 0.798 | 0.294 (0.290 to 0.299) | 0.40% | 0.09% |
| Census | 100 | 0.783 | 0.210 (0.205 to 0.215) | 0.10% | 0.06% |
| Credit card | 2 | 0.538 | 0.346 (0.342 to 0.350) | 1.16% | 0.02% |
| Credit card | 5 | 0.539 | 0.239 (0.235 to 0.245) | 0.27% | 0.02% |
| Credit card | 20 | 0.537 | 0.162 (0.158 to 0.167) | 0.07% | 0.03% |
| Credit card | 100 | 0.532 | 0.105 (0.100 to 0.109) | 0.01% | 0.01% |

A leaf of 100 on the Census table is more useful than the Chow-Liu tree of the main table and leaks
less (0.783 against 0.743, and 0.210 against 0.394). It was looked at after the claims were settled and
does not change the outcome of claim 2.

**Exact copies.** CART reproduced 2.76% of Census members exactly, against 0.10% of non-members. On the
credit card table it was 0.27% against 0.03%.

**Attribute inference.** From CART output, race was guessed correctly for 77.1% of Census members and
75.9% of non-members. Always guessing the largest group gives 69.0%. Marital status on the credit card
table: 73.6% and 71.8%, against 53.2%. Most of the accuracy is a pattern in the population. Only the
gap of one to two points points to members.

**Telling real from synthetic.** A classifier separated CART output from real rows with an AUC of 0.547 on
the Census table, close to a coin flip. The table that looks most real is also the one that leaks most.

**Table size.** Leakage falls as the fitted table grows. For CART on the Census table the advantage was
0.475 at 2,000 rows, 0.408 at 10,000 and 0.342 at 40,000.

![Leakage by table size](../figures/leakage_by_table_size.png)
