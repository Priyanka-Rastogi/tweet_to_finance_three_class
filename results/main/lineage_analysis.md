# Lineage and selection analysis (derived from saved files only)

## Candidate lineage (zero-demo scores; refinement set → selection set)

| id | origin | prompt tokens | refine macro-F1 | selection macro-F1 (no demos) |
|---|---|---|---|---|
| I00 | baseline | 37 | 0.457 | 0.444 |
| I01 | initial_attempt_5 | 37 | 0.571 | 0.546 |
| I02 | initial_attempt_7 | 38 | 0.495 | 0.483 |
| I03 | initial_attempt_9 | 51 | 0.527 | 0.537 |
| I04 | initial_attempt_13 | 92 | 0.588 | 0.598 |
| I05 | initial_attempt_15 | 91 | 0.172 | 0.174 |
| I06 | refine_round1_from_I04 | 42 | 0.447 | 0.433 |
| I07 | refine_round1_from_I04 | 61 | 0.559 | 0.553 |

I04 (best zero-demo, = B) is an **initial proposal**. The only error-guided revisions are I06 and I07 (round 1, parent I04); neither beat its parent with zero demonstrations on either set. Round 2 never ran (gain < 0.005).

## D vs E on matched slots (selection set; same instruction/size/set-index, only demo source differs)

| seed | mean sel-F1 random (59 slots) | mean sel-F1 diverse | E>D slots | D>E slots | ties | best D | best E |
|---|---|---|---|---|---|---|---|
| 0 | 0.467 | 0.465 | 25 | 32 | 2 | cfg55 I07/3 0.598 | cfg58 I07/3 0.616 |
| 1 | 0.457 | 0.449 | 24 | 30 | 5 | cfg00 I04/0 0.598 | cfg00 I04/0 0.598 |
| 2 | 0.463 | 0.464 | 32 | 25 | 2 | cfg00 I04/0 0.598 | cfg57 I07/3 0.605 |

## Mean selection macro-F1 of evaluated *with-demonstration* configurations, pooled over seeds

| group | random | diverse | n configs each |
|---|---|---|---|
| instruction I00 (baseline) | 0.484 | 0.486 | 21 |
| instruction I01 (initial_attempt_5) | 0.473 | 0.484 | 22 |
| instruction I02 (initial_attempt_7) | 0.533 | 0.517 | 22 |
| instruction I03 (initial_attempt_9) | 0.504 | 0.486 | 23 |
| instruction I04 (initial_attempt_13) | 0.511 | 0.522 | 22 |
| instruction I05 (initial_attempt_15) | 0.169 | 0.173 | 22 |
| instruction I06 (refine_round1_from_I04) | 0.483 | 0.480 | 24 |
| instruction I07 (refine_round1_from_I04) | 0.542 | 0.528 | 21 |
| 3 demonstrations | 0.450 | 0.453 | 91 |
| 6 demonstrations | 0.475 | 0.466 | 86 |

Selection-set scores are from the 300-example selection set; they are *not* test scores.

## Source-selection score vs final scores (macro-F1)

| run | prompt | selection (300, source) | source test (900, source) | target (2259) |
|---|---|---|---|---|
| D_seed0 | I07 + 3 demos | 0.598 | 0.556 | 0.586 |
| E_seed0 | I07 + 3 demos | 0.616 | 0.557 | 0.566 |
| C_seed0 | I00 + 6 demos | nan | 0.488 | 0.360 |
| D_seed1 | I04 + 0 demos | 0.598 | 0.584 | 0.421 |
| E_seed1 | I04 + 0 demos | 0.598 | 0.584 | 0.421 |
| C_seed1 | I00 + 6 demos | nan | 0.462 | 0.293 |
| D_seed2 | I04 + 0 demos | 0.598 | 0.584 | 0.421 |
| E_seed2 | I07 + 3 demos | 0.605 | 0.567 | 0.573 |
| C_seed2 | I00 + 6 demos | nan | 0.466 | 0.279 |
| A | I00 + 0 demos | 0.444 | 0.463 | 0.329 |
| B | I04 + 0 demos | 0.598 | 0.584 | 0.421 |
