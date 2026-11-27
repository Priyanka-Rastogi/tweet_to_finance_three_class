# Stage 2 (calib-v1) results — uncalibrated vs contextually calibrated, frozen A–E prompts

Calibrated = `score − log max(q, 1e-8)`, q from content-free inputs `N/A`, `[MASK]`, `""` (Zhao et al. 2021 adaptation; strength 1.0; nothing tuned). Source test: 900, class-balanced. Target: 2259, natural distribution (61.4% neutral). Target results are exploratory (Financial PhraseBank already inspected). Seeds that selected identical prompts are the *same prediction evidence*, so the unique-prompt table is primary.

## Prompt-specific content-free bias q (negative / neutral / positive)

| prompt | conditions | q | content-free prefix tokens |
|---|---|---|---|
| P00 | D_seed0 | [0.148, 0.721, 0.131] | [182, 182, 180] |
| P01 | E_seed0 | [0.125, 0.725, 0.15] | [170, 170, 168] |
| P02 | C_seed0 | [0.108, 0.638, 0.254] | [234, 234, 232] |
| P03 | D_seed1, E_seed1, D_seed2, B | [0.17, 0.685, 0.145] | [94, 94, 92] |
| P04 | C_seed1 | [0.097, 0.591, 0.312] | [258, 258, 256] |
| P05 | E_seed2 | [0.076, 0.768, 0.156] | [186, 186, 184] |
| P06 | C_seed2 | [0.081, 0.65, 0.269] | [251, 251, 249] |
| P07 | A | [0.227, 0.401, 0.372] | [39, 39, 37] |

## source_test — unique prompts

| prompt (conditions) | acc unc → cal | macro-F1 unc → cal | recall neg/neu/pos unc | recall neg/neu/pos cal | predicted share neg/neu/pos unc | predicted share cal | TV(pred,gold) unc → cal |
|---|---|---|---|---|---|---|---|
| P00 (D_seed0) | 0.570 → 0.578 | 0.556 → 0.472 | [0.817, 0.337, 0.557] | [0.86, 0.017, 0.857] | [0.422, 0.261, 0.317] | [0.497, 0.011, 0.492] | 0.089 → 0.322 |
| P01 (E_seed0) | 0.589 → 0.577 | 0.557 → 0.464 | [0.837, 0.233, 0.697] | [0.897, 0.003, 0.83] | [0.443, 0.168, 0.389] | [0.538, 0.004, 0.458] | 0.166 → 0.329 |
| P02 (C_seed0) | 0.558 → 0.566 | 0.488 → 0.463 | [0.82, 0.077, 0.777] | [0.927, 0.013, 0.757] | [0.447, 0.074, 0.479] | [0.57, 0.021, 0.409] | 0.259 → 0.312 |
| P03 (D_seed1, E_seed1, D_seed2, B) | 0.599 → 0.566 | 0.584 → 0.497 | [0.71, 0.34, 0.747] | [0.757, 0.097, 0.843] | [0.36, 0.213, 0.427] | [0.41, 0.052, 0.538] | 0.120 → 0.281 |
| P04 (C_seed1) | 0.547 → 0.581 | 0.462 → 0.467 | [0.687, 0.043, 0.91] | [0.87, 0.003, 0.87] | [0.34, 0.026, 0.634] | [0.497, 0.003, 0.5] | 0.308 → 0.330 |
| P05 (E_seed2) | 0.573 → 0.576 | 0.567 → 0.472 | [0.737, 0.377, 0.607] | [0.917, 0.02, 0.79] | [0.361, 0.286, 0.353] | [0.551, 0.017, 0.432] | 0.048 → 0.317 |
| P06 (C_seed2) | 0.539 → 0.570 | 0.466 → 0.461 | [0.653, 0.06, 0.903] | [0.823, 0.007, 0.88] | [0.31, 0.042, 0.648] | [0.45, 0.007, 0.543] | 0.314 → 0.327 |
| P07 (A) | 0.576 → 0.576 | 0.463 → 0.464 | [0.917, 0.0, 0.81] | [0.953, 0.0, 0.773] | [0.568, 0.004, 0.428] | [0.621, 0.001, 0.378] | 0.329 → 0.332 |

**Paired bootstrap, calibrated − uncalibrated, per unique prompt (2000 resamples of test examples; conditional on the saved prompts — no search/proposal/demo-sampling uncertainty).**

| prompt | Δacc | Δmacro-F1 | ΔF1 neg | ΔF1 neu | ΔF1 pos | Δrecall neg | Δrecall neu | Δrecall pos |
|---|---|---|---|---|---|---|---|---|
| P00 | +0.008 [-0.023, +0.040] | -0.084 [-0.112, -0.053] | -0.030 [-0.052, -0.008] | -0.344 [-0.399, -0.288] | +0.122 [+0.081, +0.162] | +0.043 [+0.016, +0.074] | -0.319 [-0.375, -0.268] | +0.301 [+0.248, +0.351] |
| P01 | -0.012 [-0.038, +0.013] | -0.093 [-0.120, -0.066] | -0.032 [-0.053, -0.011] | -0.303 [-0.358, -0.250] | +0.057 [+0.027, +0.086] | +0.061 [+0.036, +0.088] | -0.230 [-0.279, -0.186] | +0.134 [+0.091, +0.177] |
| P02 | +0.008 [-0.011, +0.027] | -0.025 [-0.047, -0.004] | -0.017 [-0.042, +0.007] | -0.100 [-0.145, -0.059] | +0.042 [+0.018, +0.065] | +0.107 [+0.073, +0.141] | -0.063 [-0.093, -0.037] | -0.020 [-0.052, +0.010] |
| P03 | -0.033 [-0.057, -0.010] | -0.087 [-0.112, -0.061] | -0.004 [-0.026, +0.019] | -0.247 [-0.302, -0.190] | -0.010 [-0.034, +0.015] | +0.047 [+0.017, +0.077] | -0.243 [-0.290, -0.196] | +0.097 [+0.065, +0.132] |
| P04 | +0.034 [+0.014, +0.054] | +0.005 [-0.017, +0.026] | +0.019 [-0.015, +0.054] | -0.073 [-0.115, -0.034] | +0.069 [+0.048, +0.090] | +0.183 [+0.140, +0.226] | -0.040 [-0.063, -0.018] | -0.040 [-0.067, -0.016] |
| P05 | +0.003 [-0.030, +0.034] | -0.094 [-0.124, -0.064] | -0.017 [-0.051, +0.018] | -0.366 [-0.418, -0.313] | +0.100 [+0.065, +0.134] | +0.180 [+0.138, +0.225] | -0.356 [-0.409, -0.306] | +0.184 [+0.139, +0.232] |
| P06 | +0.031 [+0.012, +0.051] | -0.005 [-0.027, +0.017] | +0.024 [-0.009, +0.058] | -0.093 [-0.138, -0.053] | +0.055 [+0.036, +0.075] | +0.170 [+0.130, +0.215] | -0.053 [-0.081, -0.030] | -0.024 [-0.050, +0.000] |
| P07 | +0.000 [-0.011, +0.010] | +0.001 [-0.008, +0.010] | -0.012 [-0.027, +0.002] | +0.000 [+0.000, +0.000] | +0.016 [-0.003, +0.033] | +0.037 [+0.017, +0.060] | +0.000 [+0.000, +0.000] | -0.037 [-0.060, -0.016] |

## source_test — per condition and seed (as requested; duplicates flagged)

| Cond | seeds acc unc / cal | seeds macro-F1 unc / cal | mean±sd acc unc | mean±sd acc cal | mean±sd F1 unc | mean±sd F1 cal | note |
|---|---|---|---|---|---|---|---|
| A | 0.576/0.576 | 0.463/0.464 | 0.5756 (single run) | 0.5756 (single run) | 0.4626 (single run) | 0.4636 (single run) | deterministic |
| B | 0.599/0.566 | 0.584/0.497 | 0.5989 (single run) | 0.5656 (single run) | 0.5841 (single run) | 0.4971 (single run) | deterministic |
| C | 0.558/0.566 ; 0.547/0.581 ; 0.539/0.570 | 0.488/0.463 ; 0.462/0.467 ; 0.466/0.461 | 0.5478 ± 0.0095 | 0.5722 ± 0.0080 | 0.4720 ± 0.0138 | 0.4637 ± 0.0031 | 3 unique prompt(s) over 3 seeds |
| D | 0.570/0.578 ; 0.599/0.566 ; 0.599/0.566 | 0.556/0.472 ; 0.584/0.497 ; 0.584/0.497 | 0.5893 ± 0.0167 | 0.5696 ± 0.0071 | 0.5749 ± 0.0160 | 0.4886 ± 0.0147 | 2 unique prompt(s) over 3 seeds — duplicates, not independent |
| E | 0.589/0.577 ; 0.599/0.566 ; 0.573/0.576 | 0.557/0.464 ; 0.584/0.497 ; 0.567/0.472 | 0.5870 ± 0.0129 | 0.5726 ± 0.0061 | 0.5695 ± 0.0136 | 0.4778 ± 0.0172 | 3 unique prompt(s) over 3 seeds |

Seed-averaged calibrated − uncalibrated bootstrap per condition (conditional on saved prompts; duplicate-prompt seeds are not independent):

| Cond | Δacc [95% CI] | Δmacro-F1 [95% CI] |
|---|---|---|
| A | +0.000 [-0.011, +0.010] | +0.001 [-0.008, +0.010] |
| B | -0.033 [-0.057, -0.010] | -0.087 [-0.112, -0.061] |
| C | +0.024 [+0.009, +0.040] | -0.008 [-0.025, +0.009] |
| D | -0.019 [-0.041, +0.002] | -0.086 [-0.107, -0.065] |
| E | -0.014 [-0.036, +0.006] | -0.091 [-0.111, -0.071] |

**Labelled confusion matrices (source_test; rows gold, cols predicted; order negative, neutral, positive)**

`P00 (D_seed0…) uncalibrated` P=[0.645, 0.43, 0.586] R=[0.817, 0.337, 0.557] F1=[0.721, 0.378, 0.571] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 245 | 27 | 28 |
| **neutral** | 109 | 101 | 90 |
| **positive** | 26 | 107 | 167 |

`P00 (D_seed0…) calibrated` P=[0.577, 0.5, 0.58] R=[0.86, 0.017, 0.857] F1=[0.691, 0.032, 0.692] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 258 | 1 | 41 |
| **neutral** | 150 | 5 | 145 |
| **positive** | 39 | 4 | 257 |

`P01 (E_seed0…) uncalibrated` P=[0.629, 0.464, 0.597] R=[0.837, 0.233, 0.697] F1=[0.718, 0.31, 0.643] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 251 | 18 | 31 |
| **neutral** | 120 | 70 | 110 |
| **positive** | 28 | 63 | 209 |

`P01 (E_seed0…) calibrated` P=[0.556, 0.25, 0.604] R=[0.897, 0.003, 0.83] F1=[0.686, 0.007, 0.699] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 269 | 0 | 31 |
| **neutral** | 167 | 1 | 132 |
| **positive** | 48 | 3 | 249 |

`P02 (C_seed0…) uncalibrated` P=[0.612, 0.343, 0.541] R=[0.82, 0.077, 0.777] F1=[0.701, 0.125, 0.637] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 246 | 10 | 44 |
| **neutral** | 123 | 23 | 154 |
| **positive** | 33 | 34 | 233 |

`P02 (C_seed0…) calibrated` P=[0.542, 0.211, 0.617] R=[0.927, 0.013, 0.757] F1=[0.684, 0.025, 0.68] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 278 | 1 | 21 |
| **neutral** | 176 | 4 | 120 |
| **positive** | 59 | 14 | 227 |

`P03 (D_seed1…) uncalibrated` P=[0.657, 0.531, 0.583] R=[0.71, 0.34, 0.747] F1=[0.683, 0.415, 0.655] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 213 | 39 | 48 |
| **neutral** | 86 | 102 | 112 |
| **positive** | 25 | 51 | 224 |

`P03 (D_seed1…) calibrated` P=[0.615, 0.617, 0.523] R=[0.757, 0.097, 0.843] F1=[0.679, 0.167, 0.645] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 227 | 7 | 66 |
| **neutral** | 106 | 29 | 165 |
| **positive** | 36 | 11 | 253 |

`P04 (C_seed1…) uncalibrated` P=[0.673, 0.565, 0.478] R=[0.687, 0.043, 0.91] F1=[0.68, 0.08, 0.627] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 206 | 3 | 91 |
| **neutral** | 80 | 13 | 207 |
| **positive** | 20 | 7 | 273 |

`P04 (C_seed1…) calibrated` P=[0.584, 0.333, 0.58] R=[0.87, 0.003, 0.87] F1=[0.699, 0.007, 0.696] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 261 | 0 | 39 |
| **neutral** | 149 | 1 | 150 |
| **positive** | 37 | 2 | 261 |

`P05 (E_seed2…) uncalibrated` P=[0.68, 0.44, 0.572] R=[0.737, 0.377, 0.607] F1=[0.707, 0.406, 0.589] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 221 | 45 | 34 |
| **neutral** | 85 | 113 | 102 |
| **positive** | 19 | 99 | 182 |

`P05 (E_seed2…) calibrated` P=[0.554, 0.4, 0.609] R=[0.917, 0.02, 0.79] F1=[0.691, 0.038, 0.688] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 275 | 0 | 25 |
| **neutral** | 167 | 6 | 127 |
| **positive** | 54 | 9 | 237 |

`P06 (C_seed2…) uncalibrated` P=[0.703, 0.474, 0.465] R=[0.653, 0.06, 0.903] F1=[0.677, 0.107, 0.614] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 196 | 7 | 97 |
| **neutral** | 67 | 18 | 215 |
| **positive** | 16 | 13 | 271 |

`P06 (C_seed2…) calibrated` P=[0.61, 0.333, 0.54] R=[0.823, 0.007, 0.88] F1=[0.701, 0.013, 0.669] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 247 | 0 | 53 |
| **neutral** | 126 | 2 | 172 |
| **positive** | 32 | 4 | 264 |

`P07 (A…) uncalibrated` P=[0.538, 0.0, 0.631] R=[0.917, 0.0, 0.81] F1=[0.678, 0.0, 0.709] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 275 | 0 | 25 |
| **neutral** | 183 | 0 | 117 |
| **positive** | 53 | 4 | 243 |

`P07 (A…) calibrated` P=[0.512, 0.0, 0.682] R=[0.953, 0.0, 0.773] F1=[0.666, 0.0, 0.725] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 286 | 0 | 14 |
| **neutral** | 206 | 0 | 94 |
| **positive** | 67 | 1 | 232 |


## target — unique prompts

| prompt (conditions) | acc unc → cal | macro-F1 unc → cal | recall neg/neu/pos unc | recall neg/neu/pos cal | predicted share neg/neu/pos unc | predicted share cal | TV(pred,gold) unc → cal |
|---|---|---|---|---|---|---|---|
| P00 (D_seed0) | 0.566 → 0.336 | 0.586 → 0.348 | [0.637, 0.401, 0.93] | [0.591, 0.017, 0.974] | [0.128, 0.262, 0.61] | [0.15, 0.011, 0.839] | 0.357 → 0.602 |
| P01 (E_seed0) | 0.545 → 0.346 | 0.566 → 0.354 | [0.62, 0.372, 0.926] | [0.723, 0.012, 0.958] | [0.128, 0.247, 0.625] | [0.205, 0.008, 0.787] | 0.373 → 0.606 |
| P02 (C_seed0) | 0.351 → 0.346 | 0.360 → 0.351 | [0.426, 0.076, 0.982] | [0.696, 0.017, 0.96] | [0.099, 0.049, 0.853] | [0.203, 0.01, 0.787] | 0.600 → 0.603 |
| P03 (D_seed1, E_seed1, D_seed2, B) | 0.400 → 0.360 | 0.421 → 0.375 | [0.967, 0.08, 0.875] | [0.967, 0.01, 0.888] | [0.271, 0.05, 0.679] | [0.266, 0.006, 0.728] | 0.564 → 0.607 |
| P04 (C_seed1) | 0.310 → 0.333 | 0.293 → 0.344 | [0.281, 0.034, 0.998] | [0.594, 0.014, 0.97] | [0.063, 0.021, 0.916] | [0.153, 0.008, 0.838] | 0.664 → 0.605 |
| P05 (E_seed2) | 0.602 → 0.356 | 0.573 → 0.360 | [0.386, 0.512, 0.937] | [0.693, 0.033, 0.961] | [0.075, 0.343, 0.583] | [0.21, 0.021, 0.769] | 0.330 → 0.593 |
| P06 (C_seed2) | 0.309 → 0.310 | 0.279 → 0.300 | [0.218, 0.048, 0.993] | [0.399, 0.014, 0.981] | [0.05, 0.031, 0.919] | [0.114, 0.009, 0.877] | 0.667 → 0.625 |
| P07 (A) | 0.347 → 0.336 | 0.329 → 0.325 | [0.98, 0.001, 0.849] | [0.99, 0.001, 0.804] | [0.467, 0.001, 0.533] | [0.574, 0.0, 0.425] | 0.613 → 0.613 |

**Paired bootstrap, calibrated − uncalibrated, per unique prompt (2000 resamples of test examples; conditional on the saved prompts — no search/proposal/demo-sampling uncertainty).**

| prompt | Δacc | Δmacro-F1 | ΔF1 neg | ΔF1 neu | ΔF1 pos | Δrecall neg | Δrecall neu | Δrecall pos |
|---|---|---|---|---|---|---|---|---|
| P00 | -0.231 [-0.249, -0.212] | -0.238 [-0.257, -0.221] | -0.092 [-0.122, -0.063] | -0.528 [-0.556, -0.500] | -0.094 [-0.106, -0.083] | -0.046 [-0.080, -0.011] | -0.384 [-0.410, -0.358] | +0.044 [+0.029, +0.062] |
| P01 | -0.199 [-0.219, -0.180] | -0.212 [-0.231, -0.194] | -0.063 [-0.095, -0.030] | -0.507 [-0.535, -0.478] | -0.068 [-0.079, -0.056] | +0.103 [+0.070, +0.139] | -0.360 [-0.385, -0.334] | +0.032 [+0.016, +0.048] |
| P02 | -0.006 [-0.018, +0.007] | -0.009 [-0.027, +0.010] | +0.064 [+0.018, +0.110] | -0.108 [-0.130, -0.087] | +0.018 [+0.010, +0.025] | +0.272 [+0.219, +0.321] | -0.059 [-0.072, -0.047] | -0.022 [-0.037, -0.009] |
| P03 | -0.040 [-0.049, -0.031] | -0.046 [-0.057, -0.035] | +0.008 [-0.001, +0.018] | -0.128 [-0.152, -0.105] | -0.017 [-0.023, -0.011] | +0.000 [+0.000, +0.000] | -0.070 [-0.084, -0.057] | +0.012 [+0.004, +0.023] |
| P04 | +0.023 [+0.012, +0.033] | +0.051 [+0.031, +0.070] | +0.174 [+0.122, +0.228] | -0.038 [-0.053, -0.025] | +0.018 [+0.011, +0.024] | +0.314 [+0.260, +0.366] | -0.020 [-0.028, -0.013] | -0.028 [-0.043, -0.015] |
| P05 | -0.247 [-0.269, -0.224] | -0.213 [-0.236, -0.189] | +0.046 [-0.007, +0.098] | -0.593 [-0.621, -0.565] | -0.091 [-0.105, -0.077] | +0.307 [+0.256, +0.360] | -0.479 [-0.506, -0.452] | +0.024 [+0.005, +0.044] |
| P06 | +0.001 [-0.008, +0.010] | +0.021 [+0.003, +0.039] | +0.115 [+0.068, +0.161] | -0.062 [-0.079, -0.045] | +0.010 [+0.006, +0.015] | +0.182 [+0.141, +0.226] | -0.033 [-0.043, -0.024] | -0.012 [-0.023, -0.004] |
| P07 | -0.011 [-0.015, -0.006] | -0.004 [-0.009, +0.001] | -0.063 [-0.072, -0.053] | -0.001 [-0.004, +0.000] | +0.052 [+0.039, +0.065] | +0.010 [+0.000, +0.023] | -0.001 [-0.002, +0.000] | -0.046 [-0.063, -0.029] |

## target — per condition and seed (as requested; duplicates flagged)

| Cond | seeds acc unc / cal | seeds macro-F1 unc / cal | mean±sd acc unc | mean±sd acc cal | mean±sd F1 unc | mean±sd F1 cal | note |
|---|---|---|---|---|---|---|---|
| A | 0.347/0.336 | 0.329/0.325 | 0.3466 (single run) | 0.3360 (single run) | 0.3289 (single run) | 0.3249 (single run) | deterministic |
| B | 0.400/0.360 | 0.421/0.375 | 0.3997 (single run) | 0.3599 (single run) | 0.4210 (single run) | 0.3751 (single run) | deterministic |
| C | 0.351/0.346 ; 0.310/0.333 ; 0.309/0.310 | 0.360/0.351 ; 0.293/0.344 ; 0.279/0.300 | 0.3236 ± 0.0242 | 0.3295 ± 0.0182 | 0.3105 ± 0.0433 | 0.3313 ± 0.0277 | 3 unique prompt(s) over 3 seeds |
| D | 0.566/0.336 ; 0.400/0.360 ; 0.400/0.360 | 0.586/0.348 ; 0.421/0.375 ; 0.421/0.375 | 0.4552 ± 0.0961 | 0.3518 ± 0.0141 | 0.4759 ± 0.0952 | 0.3659 ± 0.0159 | 2 unique prompt(s) over 3 seeds — duplicates, not independent |
| E | 0.545/0.346 ; 0.400/0.360 ; 0.602/0.356 | 0.566/0.354 ; 0.421/0.375 ; 0.573/0.360 | 0.5159 ± 0.1045 | 0.3540 ± 0.0071 | 0.5201 ± 0.0860 | 0.3629 ± 0.0110 | 3 unique prompt(s) over 3 seeds |

Seed-averaged calibrated − uncalibrated bootstrap per condition (conditional on saved prompts; duplicate-prompt seeds are not independent):

| Cond | Δacc [95% CI] | Δmacro-F1 [95% CI] |
|---|---|---|
| A | -0.011 [-0.015, -0.006] | -0.004 [-0.009, +0.001] |
| B | -0.040 [-0.049, -0.031] | -0.046 [-0.057, -0.035] |
| C | +0.006 [-0.002, +0.014] | +0.021 [+0.007, +0.035] |
| D | -0.103 [-0.113, -0.094] | -0.110 [-0.119, -0.101] |
| E | -0.162 [-0.176, -0.148] | -0.157 [-0.170, -0.144] |

**Labelled confusion matrices (target; rows gold, cols predicted; order negative, neutral, positive)**

`P00 (D_seed0…) uncalibrated` P=[0.666, 0.939, 0.385] R=[0.637, 0.401, 0.93] F1=[0.651, 0.562, 0.544] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 193 | 14 | 96 |
| **neutral** | 79 | 556 | 751 |
| **positive** | 18 | 22 | 530 |

`P00 (D_seed0…) calibrated` P=[0.53, 0.96, 0.293] R=[0.591, 0.017, 0.974] F1=[0.559, 0.034, 0.45] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 179 | 1 | 123 |
| **neutral** | 144 | 24 | 1218 |
| **positive** | 15 | 0 | 555 |

`P01 (E_seed0…) uncalibrated` P=[0.651, 0.926, 0.374] R=[0.62, 0.372, 0.926] F1=[0.635, 0.531, 0.533] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 188 | 18 | 97 |
| **neutral** | 82 | 516 | 788 |
| **positive** | 19 | 23 | 528 |

`P01 (E_seed0…) calibrated` P=[0.473, 0.944, 0.307] R=[0.723, 0.012, 0.958] F1=[0.572, 0.024, 0.465] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 219 | 1 | 83 |
| **neutral** | 220 | 17 | 1149 |
| **positive** | 24 | 0 | 546 |

`P02 (C_seed0…) uncalibrated` P=[0.578, 0.955, 0.291] R=[0.426, 0.076, 0.982] F1=[0.49, 0.14, 0.449] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 129 | 2 | 172 |
| **neutral** | 87 | 105 | 1194 |
| **positive** | 7 | 3 | 560 |

`P02 (C_seed0…) calibrated` P=[0.46, 1.0, 0.308] R=[0.696, 0.017, 0.96] F1=[0.554, 0.033, 0.466] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 211 | 0 | 92 |
| **neutral** | 225 | 23 | 1138 |
| **positive** | 23 | 0 | 547 |

`P03 (D_seed1…) uncalibrated` P=[0.479, 0.982, 0.325] R=[0.967, 0.08, 0.875] F1=[0.64, 0.148, 0.474] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 293 | 0 | 10 |
| **neutral** | 250 | 111 | 1025 |
| **positive** | 69 | 2 | 499 |

`P03 (D_seed1…) calibrated` P=[0.488, 1.0, 0.308] R=[0.967, 0.01, 0.888] F1=[0.648, 0.02, 0.457] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 293 | 0 | 10 |
| **neutral** | 244 | 14 | 1128 |
| **positive** | 64 | 0 | 506 |

`P04 (C_seed1…) uncalibrated` P=[0.599, 0.979, 0.275] R=[0.281, 0.034, 0.998] F1=[0.382, 0.066, 0.431] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 85 | 1 | 217 |
| **neutral** | 56 | 47 | 1283 |
| **positive** | 1 | 0 | 569 |

`P04 (C_seed1…) calibrated` P=[0.52, 1.0, 0.292] R=[0.594, 0.014, 0.97] F1=[0.555, 0.027, 0.449] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 180 | 0 | 123 |
| **neutral** | 149 | 19 | 1218 |
| **positive** | 17 | 0 | 553 |

`P05 (E_seed2…) uncalibrated` P=[0.692, 0.917, 0.406] R=[0.386, 0.512, 0.937] F1=[0.496, 0.657, 0.566] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 117 | 36 | 150 |
| **neutral** | 44 | 710 | 632 |
| **positive** | 8 | 28 | 534 |

`P05 (E_seed2…) calibrated` P=[0.443, 0.979, 0.315] R=[0.693, 0.033, 0.961] F1=[0.541, 0.064, 0.475] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 210 | 1 | 92 |
| **neutral** | 242 | 46 | 1098 |
| **positive** | 22 | 0 | 548 |

`P06 (C_seed2…) uncalibrated` P=[0.589, 0.943, 0.273] R=[0.218, 0.048, 0.993] F1=[0.318, 0.091, 0.428] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 66 | 3 | 234 |
| **neutral** | 43 | 66 | 1277 |
| **positive** | 3 | 1 | 566 |

`P06 (C_seed2…) calibrated` P=[0.471, 1.0, 0.282] R=[0.399, 0.014, 0.981] F1=[0.432, 0.028, 0.438] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 121 | 0 | 182 |
| **neutral** | 125 | 20 | 1241 |
| **positive** | 11 | 0 | 559 |

`P07 (A…) uncalibrated` P=[0.282, 1.0, 0.402] R=[0.98, 0.001, 0.849] F1=[0.438, 0.003, 0.546] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 297 | 0 | 6 |
| **neutral** | 671 | 2 | 713 |
| **positive** | 86 | 0 | 484 |

`P07 (A…) calibrated` P=[0.231, 1.0, 0.477] R=[0.99, 0.001, 0.804] F1=[0.375, 0.001, 0.598] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 300 | 0 | 3 |
| **neutral** | 885 | 1 | 500 |
| **positive** | 112 | 0 | 458 |

## Descriptive majority-class reference (uses the observed evaluation distribution; not available to a real deployment)

{
 "source_test": {
  "counts": [
   300,
   300,
   300
  ],
  "constant_predictors_with_max_support": {
   "negative": {
    "accuracy": 0.3333333333333333,
    "macro_f1": 0.16666666666666666
   },
   "neutral": {
    "accuracy": 0.3333333333333333,
    "macro_f1": 0.16666666666666666
   },
   "positive": {
    "accuracy": 0.3333333333333333,
    "macro_f1": 0.16666666666666666
   }
  }
 },
 "target": {
  "counts": [
   303,
   1386,
   570
  ],
  "constant_predictors_with_max_support": {
   "neutral": {
    "accuracy": 0.6135458167330677,
    "macro_f1": 0.25349794238683127
   }
  }
 }
}

## Costs (reported separately)

- **Calibration overhead:** 24 content-free forward passes (8 unique prompts × 3 inputs), 4226 prompt tokens, 0.72 s (first run; the rerun after the CSV-parse fix read them from the stage-2 cache); post-hoc score adjustment for 22 prediction files 0.2 s. Ordinary inference is unchanged (calibration adds one subtraction per query).
- **Reuse audit (not part of calibration; verification only):** full re-scoring of 8 unique prompts × (900 + 2259): 25272 forward passes, 5126986 tokens, 360 s (measured in the first run, whose scoring is what the stage-2 cache holds; the rerun after the CSV-parse fix re-used that cache: 25272 cache hits, 15 s); max |Δ log-prob| vs stage-1 saved scores = 0.00e+00; uncalibrated prediction flips = 0.
- Peak GPU memory 1.98 GB.
