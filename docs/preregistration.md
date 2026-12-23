# Claims and decision rules, fixed before the full run

This file was frozen before any membership attack was run on the real tables. Its SHA-256 is stored
in `results/preregistration.sha256`. Outcomes are in `docs/results.md`, so this file does not change.

**What had been seen by then.** Row counts, category counts, and one timing fit per generator, which
printed downstream scores, fidelity, attribute accuracy and distance summaries for that single fit.
No attack score had been computed on real data. Claims 1 and 3 therefore had no preview of their
outcome. For Claim 2 the utility half had been glimpsed in one fit and the attack half had not.

## Definitions

- **Setting**: one generator at one privacy level. Four non-private generators (independent
  marginals, Gaussian copula, Chow-Liu tree, sequential CART) and two private ones (marginals, tree)
  at epsilon 0.5, 1, 2, 4 and 8. That is 14 settings. The no-noise twins of the private generators
  are reported for context and take no part in the claims.
- **Main configurations**: `acs_main` and `uci_main`, each fitted on 10,000 rows from a pool of
  20,000. All claims are judged on these two.
- **Attack advantage**: `2 * (AUC - 0.5)` of the calibrated membership attack, averaged over 64 fits.
- **Utility**: PR AUC of gradient boosting trained on synthetic rows and scored on real test rows,
  averaged over 10 fits.
- **Intervals**: 95% percentile intervals from 1,000 bootstrap draws that resample both records and
  fits. Settings share members and resamples, so differences are paired.

## Validity checks that come first

1. **Null.** Generators are fitted on rows outside the pool while member labels stay random. For every
   null cell the advantage divided by its bootstrap standard error must be below the Bonferroni
   threshold for a 5% error rate over all null cells.
2. **Positive control.** A release that is simply the training rows must give an advantage above 0.9.

If either fails, the attack is repaired and the reason recorded before any claim is judged.

## Claim 1: distance metrics do not stand in for an attack

Rank the 14 settings by median distance to closest record (DCR), smaller meaning less private, and by
attack advantage, larger meaning less private.

- Spearman correlation above 0.8 on both datasets: the claim **fails**.
- Above 0.8 on one dataset only: **mixed**.
- At or below 0.8 on both: the claim **holds**.

The same rule is applied separately to the nearest neighbour distance ratio (NNDR).

## Claim 2: privacy and utility do not always trade off

Among the four non-private generators, look for a pair where one has both higher utility and lower
attack advantage, with both paired 95% intervals excluding zero.

- At least one such pair on either dataset: the claim **holds**. The dataset is named.
- None on either: the claim **fails**.

## Claim 3: harm under differential privacy is uneven

Judged on the private tree, averaging epsilon 1, 2, 4 and 8. The private marginals carry no
association between columns, so their downstream model is close to a coin flip for everyone and says
nothing about uneven harm.

- **3a.** Utility loss is the Brier score of the model trained on synthetic rows minus that of the
  model trained on the real member rows. The statistic is the loss in the smallest subgroup band minus
  the loss in the largest.
  - ACS: American Indian, Alaska Native and Pacific Islander records (`RAC1P` 3, 4, 5, 7) against White
    alone (1).
  - UCI: `EDUCATION` codes 0, 4, 5, 6 against university (2).
- **3b.** Attack advantage among records holding a rare category minus advantage among the rest. A
  category is rare when fewer than 0.1% of the pool hold it (under 20 people). The cut was picked from
  category counts: at 0.5%, more than half of the ACS pool would be called rare because of the
  long occupation list. The 0.5% version is reported as a check.

Each part **holds on a dataset** if its 95% interval lies above zero. Each part is reported as holds
(both datasets), mixed (one) or fails (neither), with interval widths, since a wide interval around
zero means the test could not tell.

## Everything else

Other attacks, other learners, the two smaller configurations, the large one, attribute inference,
verbatim copies and the epsilon curves are exploratory.
