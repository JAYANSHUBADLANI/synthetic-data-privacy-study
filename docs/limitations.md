# Limitations

- **One attack family.** The attack knows the generator and has shadow data from the same pool. A
  stronger one may exist, so a low advantage is not a certificate of safety. Only the differential
  privacy guarantee holds against every attacker, and it holds only as far as the code implements the
  mechanisms correctly.
- **Private generators are basic.** Better private methods exist (AIM and MST, for example). The
  epsilon curves describe these two implementations and not differential privacy in general. A
  floating point Gaussian sampler is also not a hardened one.
- **No deep generators.** Nothing here speaks about GANs, diffusion models or language models.
- **Two tables.** Fits use 2,000 to 40,000 rows and at most 24 columns.
  Leakage changes with table size and with the number of rare values.
- **One pool per configuration.** The 64 fits share a pool. Intervals cover other fits and other
  records of this kind, not another country or year.
- **Utility is one task per table.** The primary number is PR AUC of gradient boosting on one target.
  A table can be good at this and poor at other uses. PR AUC is not comparable between the two tables
  because the share of positives differs.
- **Category order.** The copula and the CART splits use code order for unordered categories. That
  costs both some fidelity.
- **Small groups.** The smallest groups have 196 test rows (Census) and 84 (credit card), and only 116
  attacked credit card records hold a rare category. Claim 3 is weakest on that table.
- **Unweighted Census rows.** Results describe these rows, not the population of either state.
- **Already protected input.** The Census file went through disclosure control before release. Raw
  survey answers would hold more extreme values, and could leak differently.
