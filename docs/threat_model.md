# Threat model

**What is released.** One synthetic table with as many rows as the private table.

**What the attacker has.** One person's full record, the synthetic table, the name and settings of the
generator, and a pool of similar records to fit shadow generators on. The attacker does not see the
fitted generator.

**What the attacker wants.** To tell whether that person was in the private table. This matters when
membership itself is sensitive: a table of defaulted loans, or of patients at one clinic.

**How strong this is.** Stronger than a casual attacker, since the shadow records come from the same
pool and the generator is known. It is a fair test for a claim of safety, which has to hold against
someone who tries. It is not the strongest attack possible. A low score bounds this attack only.

**What this study does not do.** The Census Bureau applies its own protection to public use files
before release, including top-coding, age perturbation and collapsed categories
([Census Bureau](https://www.census.gov/programs-surveys/acs/methodology/disclosure-avoidance.html)).
The study measures how much of a given input table leaks into its synthetic copy. No record is linked
to a named person or to any outside source.
