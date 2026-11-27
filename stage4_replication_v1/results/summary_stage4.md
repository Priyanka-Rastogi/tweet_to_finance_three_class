# Stage 4 (repl-v1) — replication of source-only calibration across 12 independent prompt families

Calibration procedure identical to stage 3 (C0/C1/C2/gated; dev adoption threshold 0.01; fallback C0). Unit of independent evidence = **family** (12 instruction texts, 36 prompts = 3 per family). `holdout` = stage-3 `source_holdout_v2` (fresh for these prompts); `source_test` and the **target** were seen in earlier stages for other prompts, so this replicates the effect across *prompts*, not across datasets; shared model/template/dataset pair; target remains exploratory.

## Frozen hypotheses (docs/PROTOCOL_REPLICATION.md + Amendment 1)

Strata from the uncalibrated dev hard neutral share m: starved m ≤ 0.10 (7 prompts, 5 families); near-balanced 0.20 ≤ m ≤ 0.4667 (8 prompts, 7 families); neutral-heavy m > 0.4667 (18 prompts, 10 families; descriptive only); middle 3 prompts.

| hypothesis | estimand | observed | 95% family-cluster CI | verdict (frozen rule) |
|---|---|---|---|---|
| H1 | mean Δ target macro-F1 (C1−C0), starved prompts | +0.237 | [+0.174, +0.306] | **SUPPORTED** |
| H2 | mean Δ target macro-F1 (C1−C0), near-balanced prompts (must lie in [−0.03, +0.03]) | +0.072 | [-0.018, +0.159] | **NOT SUPPORTED** |
| H3 | Spearman ρ(1/3 − m, Δ target macro-F1 C1−C0), all prompts | +0.477 | [+0.072, +0.774] | **SUPPORTED** |
| H4 | mean Δ holdout TV(hard shares, gold) (C1−C0), starved prompts (must be < 0) | -0.384 | [-0.453, -0.288] | **SUPPORTED** |
| H5 | mean Δ target macro-F1 (gated−C0), all prompts (no-harm if lower bound ≥ −0.02) | +0.093 | [+0.032, +0.168] | **NO-HARM SUPPORTED** |
| (descriptive) | mean Δ target macro-F1 (C1−C0), neutral-heavy prompts | +0.028 | [-0.033, +0.099] | no verdict (Amendment 1) |

Family-cluster bootstrap: R=1000, seed 777, 373 s; refit non-convergences: 0; fraction of replicates with an empty stratum (NaN): {"H1": 0.002, "H2": 0.0, "H3": 0.0, "H4": 0.002, "H5": 0.0, "NH": 0.0}. It captures family-to-family variability of the proposal process, calibrator-fit variability, dev/gate-selection variability and evaluation-sample variability; it excludes shared model/template/dataset-pair effects, the split draw, demonstration-draw variability beyond one set per size per family, label noise, and the fact that stratum thresholds came from stage-3 observations. No p-values; limited power with 12 families.

## Per-prompt results (macro-F1 / accuracy / hard neutral share; Δ vs C0 with conditional 95% CI)

| prompt | m (dev) | stratum | gate | target C0 F1 | target C1 F1 [Δ CI] | target C2 Δ | target gated Δ | holdout C0 F1 | holdout C1 Δ [CI] | target neutral share C0→C1 |
|---|---|---|---|---|---|---|---|---|---|---|
| F00_v0 | 0.594 | neutral-heavy | C1 | 0.595 | 0.496 [-0.121, -0.075] | -0.120 | -0.099 | 0.538 | +0.055 [+0.027, +0.085] | 0.521 → 0.168 |
| F00_v3 | 0.096 | starved | C2 | 0.187 | 0.431 [+0.219, +0.268] | +0.219 | +0.219 | 0.390 | +0.182 [+0.145, +0.219] | 0.030 → 0.185 |
| F00_v6 | 0.712 | neutral-heavy | C2 | 0.353 | 0.331 [-0.045, +0.000] | -0.018 | -0.018 | 0.423 | +0.133 [+0.097, +0.171] | 0.250 → 0.099 |
| F01_v0 | 0.011 | starved | C2 | 0.197 | 0.416 [+0.194, +0.244] | +0.223 | +0.223 | 0.360 | +0.220 [+0.185, +0.255] | 0.001 → 0.151 |
| F01_v3 | 0.358 | balanced | C2 | 0.232 | 0.277 [+0.030, +0.059] | +0.030 | +0.030 | 0.536 | +0.035 [+0.012, +0.056] | 0.053 → 0.066 |
| F01_v6 | 0.870 | neutral-heavy | C2 | 0.227 | 0.218 [-0.029, +0.010] | +0.025 | +0.025 | 0.300 | +0.233 [+0.196, +0.270] | 0.088 → 0.014 |
| F02_v0 | 0.629 | neutral-heavy | C2 | 0.471 | 0.475 [-0.023, +0.030] | -0.011 | -0.011 | 0.453 | +0.065 [+0.035, +0.096] | 0.684 → 0.230 |
| F02_v3 | 0.346 | balanced | C1 | 0.231 | 0.474 [+0.220, +0.265] | +0.214 | +0.244 | 0.419 | +0.138 [+0.105, +0.173] | 0.124 → 0.207 |
| F02_v6 | 0.623 | neutral-heavy | C2 | 0.418 | 0.490 [+0.048, +0.098] | +0.054 | +0.054 | 0.460 | +0.093 [+0.059, +0.125] | 0.360 → 0.185 |
| F03_v0 | 0.692 | neutral-heavy | C2 | 0.393 | 0.471 [+0.052, +0.103] | +0.059 | +0.059 | 0.398 | +0.205 [+0.169, +0.239] | 0.484 → 0.134 |
| F03_v3 | 0.034 | starved | C2 | 0.350 | 0.507 [+0.133, +0.181] | +0.099 | +0.099 | 0.430 | +0.140 [+0.107, +0.173] | 0.015 → 0.170 |
| F03_v6 | 0.440 | balanced | C2 | 0.421 | 0.486 [+0.046, +0.084] | +0.045 | +0.045 | 0.582 | +0.024 [+0.004, +0.043] | 0.201 → 0.166 |
| F04_v0 | 0.566 | neutral-heavy | C1 | 0.519 | 0.395 [-0.139, -0.108] | -0.162 | -0.124 | 0.535 | +0.027 [+0.001, +0.053] | 0.225 → 0.056 |
| F04_v3 | 0.452 | balanced | C2 | 0.643 | 0.548 [-0.111, -0.081] | -0.151 | -0.151 | 0.548 | +0.019 [+0.002, +0.036] | 0.373 → 0.248 |
| F04_v6 | 0.604 | neutral-heavy | C1 | 0.541 | 0.533 [-0.030, +0.013] | -0.027 | -0.008 | 0.534 | +0.049 [+0.021, +0.077] | 0.383 → 0.228 |
| F05_v0 | 0.538 | neutral-heavy | C2 | 0.322 | 0.420 [+0.071, +0.125] | +0.112 | +0.112 | 0.430 | +0.163 [+0.131, +0.196] | 0.114 → 0.066 |
| F05_v3 | 0.851 | neutral-heavy | C2 | 0.450 | 0.518 [+0.039, +0.094] | +0.066 | +0.066 | 0.361 | +0.211 [+0.172, +0.250] | 0.744 → 0.185 |
| F05_v6 | 0.747 | neutral-heavy | C2 | 0.379 | 0.432 [+0.029, +0.075] | +0.048 | +0.048 | 0.336 | +0.229 [+0.196, +0.261] | 0.394 → 0.154 |
| F06_v0 | 0.037 | starved | C2 | 0.142 | 0.512 [+0.344, +0.394] | +0.363 | +0.363 | 0.343 | +0.286 [+0.249, +0.324] | 0.007 → 0.591 |
| F06_v3 | 0.037 | starved | C2 | 0.209 | 0.544 [+0.310, +0.359] | +0.300 | +0.300 | 0.445 | +0.144 [+0.112, +0.178] | 0.016 → 0.297 |
| F06_v6 | 0.098 | starved | C2 | 0.247 | 0.631 [+0.357, +0.409] | +0.342 | +0.342 | 0.418 | +0.143 [+0.110, +0.178] | 0.045 → 0.299 |
| F07_v0 | 0.483 | neutral-heavy | C2 | 0.591 | 0.537 [-0.073, -0.034] | -0.081 | -0.081 | 0.573 | +0.015 [-0.009, +0.037] | 0.398 → 0.222 |
| F07_v3 | 0.399 | balanced | C2 | 0.356 | 0.518 [+0.139, +0.186] | +0.139 | +0.139 | 0.538 | +0.064 [+0.037, +0.092] | 0.220 → 0.291 |
| F07_v6 | 0.210 | balanced | C2 | 0.236 | 0.453 [+0.194, +0.241] | +0.222 | +0.222 | 0.451 | +0.123 [+0.090, +0.157] | 0.073 → 0.229 |
| F08_v0 | 0.124 | middle | C2 | 0.090 | 0.343 [+0.236, +0.270] | +0.211 | +0.211 | 0.273 | +0.201 [+0.166, +0.235] | 0.008 → 0.085 |
| F08_v3 | 0.993 | neutral-heavy | C2 | 0.256 | 0.504 [+0.223, +0.272] | +0.222 | +0.222 | 0.196 | +0.363 [+0.326, +0.397] | 1.000 → 0.190 |
| F08_v6 | 0.903 | neutral-heavy | C2 | 0.365 | 0.551 [+0.158, +0.214] | +0.215 | +0.215 | 0.299 | +0.220 [+0.182, +0.258] | 0.962 → 0.365 |
| F09_v0 | 0.183 | middle | C2 | 0.528 | 0.664 [+0.119, +0.152] | +0.111 | +0.111 | 0.575 | +0.040 [+0.017, +0.064] | 0.152 → 0.394 |
| F09_v3 | 0.078 | starved | C2 | 0.393 | 0.593 [+0.181, +0.218] | +0.170 | +0.170 | 0.494 | +0.102 [+0.070, +0.131] | 0.037 → 0.264 |
| F09_v6 | 0.117 | middle | C2 | 0.270 | 0.589 [+0.294, +0.344] | +0.292 | +0.292 | 0.400 | +0.179 [+0.144, +0.215] | 0.054 → 0.242 |
| F10_v0 | 0.520 | neutral-heavy | C2 | 0.442 | 0.486 [+0.022, +0.067] | +0.014 | +0.014 | 0.471 | +0.077 [+0.048, +0.108] | 0.471 → 0.198 |
| F10_v3 | 0.400 | balanced | C2 | 0.499 | 0.594 [+0.067, +0.122] | +0.026 | +0.026 | 0.363 | +0.158 [+0.128, +0.188] | 0.545 → 0.341 |
| F10_v6 | 0.930 | neutral-heavy | C2 | 0.297 | 0.557 [+0.232, +0.288] | +0.258 | +0.258 | 0.273 | +0.245 [+0.205, +0.282] | 0.988 → 0.361 |
| F11_v0 | 0.559 | neutral-heavy | C2 | 0.405 | 0.396 [-0.029, +0.012] | -0.028 | -0.028 | 0.408 | +0.084 [+0.052, +0.115] | 0.345 → 0.142 |
| F11_v3 | 0.409 | balanced | C2 | 0.548 | 0.513 [-0.058, -0.013] | -0.078 | -0.078 | 0.426 | +0.097 [+0.065, +0.127] | 0.421 → 0.215 |
| F11_v6 | 0.731 | neutral-heavy | C2 | 0.595 | 0.418 [-0.199, -0.156] | -0.182 | -0.182 | 0.407 | +0.134 [+0.097, +0.168] | 0.417 → 0.116 |

## Family-level means (mean over the family's 3 prompts)

| family | n starved/balanced/neutral-heavy | mean Δ target F1 C1 | mean Δ target F1 gated | mean Δ holdout TV C1 |
|---|---|---|---|---|
| F00 | 1/0/2 | +0.041 | +0.034 | -0.327 |
| F01 | 1/1/1 | +0.085 | +0.093 | -0.328 |
| F02 | 0/1/2 | +0.107 | +0.096 | -0.232 |
| F03 | 1/1/1 | +0.100 | +0.068 | -0.248 |
| F04 | 0/1/2 | -0.076 | -0.094 | -0.129 |
| F05 | 0/0/3 | +0.073 | +0.075 | -0.359 |
| F06 | 3/0/0 | +0.363 | +0.335 | -0.431 |
| F07 | 0/2/1 | +0.109 | +0.093 | -0.150 |
| F08 | 0/0/2 | +0.229 | +0.216 | -0.500 |
| F09 | 1/0/0 | +0.218 | +0.191 | -0.266 |
| F10 | 0/1/2 | +0.133 | +0.099 | -0.336 |
| F11 | 0/1/2 | -0.074 | -0.096 | -0.252 |

## Comparison with stage 3 (side by side, NOT pooled)

| stage-3 prompt | family | m (dev) | Δ target macro-F1 (C1−C0) |
|---|---|---|---|
| P00 | I07 | 0.320 | -0.058 |
| P01 | I07 | 0.227 | +0.015 |
| P02 | I00 | 0.073 | +0.211 |
| P03 | I04 | 0.294 | +0.014 |
| P04 | I00 | 0.023 | +0.339 |
| P05 | I07 | 0.366 | -0.018 |
| P06 | I00 | 0.068 | +0.275 |
| P07 | I00 | 0.004 | +0.221 |

## Secondary descriptive means over families (family-level means of Δ vs C0)

| dataset | variant | mean Δ macro-F1 over families (all prompts) | starved prompts only | neutral-heavy only |
|---|---|---|---|---|
| holdout | C1 | +0.136 | +0.167 | +0.143 |
| holdout | C2 | +0.140 | +0.164 | +0.151 |
| holdout | gated | +0.141 | +0.164 | +0.152 |
| source_test | C1 | +0.129 | +0.166 | +0.123 |
| source_test | C2 | +0.130 | +0.166 | +0.126 |
| source_test | gated | +0.130 | +0.166 | +0.126 |
| target | C1 | +0.109 | +0.237 | +0.028 |
| target | C2 | +0.090 | +0.209 | +0.019 |
| target | gated | +0.093 | +0.209 | +0.022 |

## Costs (separate)

- Family generation: 56 proposer calls, 2307 generated tokens, 22.6 s (56 attempts, 44 rejected: {'format': 2, 'missing_label_name': 27, 'truncated_or_unfinished': 5, 'length': 10}).
- Scoring: fit 54000 fwd / 10768056 tok / 753 s; dev 32400 fwd / 6444036 tok / 453 s; holdout 32400 fwd / 6462684 tok / 454 s; source_test 32400 fwd / 6302232 tok / 443 s; target 81324 fwd / 16421715 tok / 1156 s; apply 0.02 s; peak GPU 5.93 GB.
- Fitting (36 prompts): C1 0.069 s, C2 0.201 s. Family-cluster bootstrap 373 s CPU.
