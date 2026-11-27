## Results summary (auto-generated from saved files)


## source_test  (n=900; class-balanced 300/300/300)

| Cond | Seeds (acc / macro-F1) | Mean acc ± sd | Mean macro-F1 ± sd |
|---|---|---|---|
| A | 0.576/0.463 | 0.5756 ± n/a (deterministic, single run) | 0.4626 ± n/a (deterministic, single run) |
| B | 0.599/0.584 | 0.5989 ± n/a (deterministic, single run) | 0.5841 ± n/a (deterministic, single run) |
| C | 0.558/0.488; 0.547/0.462; 0.539/0.466 | 0.5478 ± 0.0095 | 0.4720 ± 0.0138 |
| D | 0.570/0.556; 0.599/0.584; 0.599/0.584 | 0.5893 ± 0.0167 | 0.5749 ± 0.0160 |
| E | 0.589/0.557; 0.599/0.584; 0.573/0.567 | 0.5870 ± 0.0129 | 0.5695 ± 0.0136 |

**Per-class P / R / F1 / support and confusion matrices** (rows = gold, cols = predicted; order negative, neutral, positive)


`A` — per class (neg/neu/pos): P=[0.538, 0.0, 0.631] R=[0.917, 0.0, 0.81] F1=[0.678, 0.0, 0.709] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 275 | 0 | 25 |
| **neutral** | 183 | 0 | 117 |
| **positive** | 53 | 4 | 243 |

`B` — per class (neg/neu/pos): P=[0.657, 0.531, 0.583] R=[0.71, 0.34, 0.747] F1=[0.683, 0.415, 0.655] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 213 | 39 | 48 |
| **neutral** | 86 | 102 | 112 |
| **positive** | 25 | 51 | 224 |

`C_seed0` — per class (neg/neu/pos): P=[0.612, 0.343, 0.541] R=[0.82, 0.077, 0.777] F1=[0.701, 0.125, 0.637] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 246 | 10 | 44 |
| **neutral** | 123 | 23 | 154 |
| **positive** | 33 | 34 | 233 |

`C_seed1` — per class (neg/neu/pos): P=[0.673, 0.565, 0.478] R=[0.687, 0.043, 0.91] F1=[0.68, 0.08, 0.627] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 206 | 3 | 91 |
| **neutral** | 80 | 13 | 207 |
| **positive** | 20 | 7 | 273 |

`C_seed2` — per class (neg/neu/pos): P=[0.703, 0.474, 0.465] R=[0.653, 0.06, 0.903] F1=[0.677, 0.107, 0.614] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 196 | 7 | 97 |
| **neutral** | 67 | 18 | 215 |
| **positive** | 16 | 13 | 271 |

`D_seed0` — per class (neg/neu/pos): P=[0.645, 0.43, 0.586] R=[0.817, 0.337, 0.557] F1=[0.721, 0.378, 0.571] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 245 | 27 | 28 |
| **neutral** | 109 | 101 | 90 |
| **positive** | 26 | 107 | 167 |

`D_seed1` — per class (neg/neu/pos): P=[0.657, 0.531, 0.583] R=[0.71, 0.34, 0.747] F1=[0.683, 0.415, 0.655] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 213 | 39 | 48 |
| **neutral** | 86 | 102 | 112 |
| **positive** | 25 | 51 | 224 |

`D_seed2` — per class (neg/neu/pos): P=[0.657, 0.531, 0.583] R=[0.71, 0.34, 0.747] F1=[0.683, 0.415, 0.655] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 213 | 39 | 48 |
| **neutral** | 86 | 102 | 112 |
| **positive** | 25 | 51 | 224 |

`E_seed0` — per class (neg/neu/pos): P=[0.629, 0.464, 0.597] R=[0.837, 0.233, 0.697] F1=[0.718, 0.31, 0.643] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 251 | 18 | 31 |
| **neutral** | 120 | 70 | 110 |
| **positive** | 28 | 63 | 209 |

`E_seed1` — per class (neg/neu/pos): P=[0.657, 0.531, 0.583] R=[0.71, 0.34, 0.747] F1=[0.683, 0.415, 0.655] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 213 | 39 | 48 |
| **neutral** | 86 | 102 | 112 |
| **positive** | 25 | 51 | 224 |

`E_seed2` — per class (neg/neu/pos): P=[0.68, 0.44, 0.572] R=[0.737, 0.377, 0.607] F1=[0.707, 0.406, 0.589] support=[300, 300, 300]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 221 | 45 | 34 |
| **neutral** | 85 | 113 | 102 |
| **positive** | 19 | 99 | 182 |

**Paired test-example bootstrap (2000 resamples; same resampled examples for both conditions; seed-averaged metric)** — conditional on the saved searches/prompts; does NOT include uncertainty from instruction proposal, demonstration sampling or search.

| Comparison | Δ acc (95% CI) | Δ macro-F1 (95% CI) |
|---|---|---|
| B − A | +0.0233 [-0.0078, +0.0544] | +0.1214 [+0.0920, +0.1509] |
| C − A | -0.0277 [-0.0482, -0.0059] | +0.0095 [-0.0111, +0.0323] |
| D − B | -0.0098 [-0.0204, +0.0007] | -0.0094 [-0.0202, +0.0012] |
| E − B | -0.0119 [-0.0300, +0.0059] | -0.0146 [-0.0338, +0.0038] |
| E − D | -0.0021 [-0.0137, +0.0096] | -0.0051 [-0.0177, +0.0067] |
| D − A | +0.0135 [-0.0152, +0.0407] | +0.1120 [+0.0865, +0.1378] |
| E − A | +0.0114 [-0.0170, +0.0393] | +0.1069 [+0.0805, +0.1325] |
| E − C | +0.0391 [+0.0174, +0.0607] | +0.0974 [+0.0764, +0.1188] |

## target  (n=2259; natural class distribution)

| Cond | Seeds (acc / macro-F1) | Mean acc ± sd | Mean macro-F1 ± sd |
|---|---|---|---|
| A | 0.347/0.329 | 0.3466 ± n/a (deterministic, single run) | 0.3289 ± n/a (deterministic, single run) |
| B | 0.400/0.421 | 0.3997 ± n/a (deterministic, single run) | 0.4210 ± n/a (deterministic, single run) |
| C | 0.351/0.360; 0.310/0.293; 0.309/0.279 | 0.3236 ± 0.0242 | 0.3105 ± 0.0433 |
| D | 0.566/0.586; 0.400/0.421; 0.400/0.421 | 0.4552 ± 0.0961 | 0.4759 ± 0.0952 |
| E | 0.545/0.566; 0.400/0.421; 0.602/0.573 | 0.5159 ± 0.1045 | 0.5201 ± 0.0860 |

**Per-class P / R / F1 / support and confusion matrices** (rows = gold, cols = predicted; order negative, neutral, positive)


`A` — per class (neg/neu/pos): P=[0.282, 1.0, 0.402] R=[0.98, 0.001, 0.849] F1=[0.438, 0.003, 0.546] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 297 | 0 | 6 |
| **neutral** | 671 | 2 | 713 |
| **positive** | 86 | 0 | 484 |

`B` — per class (neg/neu/pos): P=[0.479, 0.982, 0.325] R=[0.967, 0.08, 0.875] F1=[0.64, 0.148, 0.474] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 293 | 0 | 10 |
| **neutral** | 250 | 111 | 1025 |
| **positive** | 69 | 2 | 499 |

`C_seed0` — per class (neg/neu/pos): P=[0.578, 0.955, 0.291] R=[0.426, 0.076, 0.982] F1=[0.49, 0.14, 0.449] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 129 | 2 | 172 |
| **neutral** | 87 | 105 | 1194 |
| **positive** | 7 | 3 | 560 |

`C_seed1` — per class (neg/neu/pos): P=[0.599, 0.979, 0.275] R=[0.281, 0.034, 0.998] F1=[0.382, 0.066, 0.431] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 85 | 1 | 217 |
| **neutral** | 56 | 47 | 1283 |
| **positive** | 1 | 0 | 569 |

`C_seed2` — per class (neg/neu/pos): P=[0.589, 0.943, 0.273] R=[0.218, 0.048, 0.993] F1=[0.318, 0.091, 0.428] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 66 | 3 | 234 |
| **neutral** | 43 | 66 | 1277 |
| **positive** | 3 | 1 | 566 |

`D_seed0` — per class (neg/neu/pos): P=[0.666, 0.939, 0.385] R=[0.637, 0.401, 0.93] F1=[0.651, 0.562, 0.544] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 193 | 14 | 96 |
| **neutral** | 79 | 556 | 751 |
| **positive** | 18 | 22 | 530 |

`D_seed1` — per class (neg/neu/pos): P=[0.479, 0.982, 0.325] R=[0.967, 0.08, 0.875] F1=[0.64, 0.148, 0.474] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 293 | 0 | 10 |
| **neutral** | 250 | 111 | 1025 |
| **positive** | 69 | 2 | 499 |

`D_seed2` — per class (neg/neu/pos): P=[0.479, 0.982, 0.325] R=[0.967, 0.08, 0.875] F1=[0.64, 0.148, 0.474] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 293 | 0 | 10 |
| **neutral** | 250 | 111 | 1025 |
| **positive** | 69 | 2 | 499 |

`E_seed0` — per class (neg/neu/pos): P=[0.651, 0.926, 0.374] R=[0.62, 0.372, 0.926] F1=[0.635, 0.531, 0.533] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 188 | 18 | 97 |
| **neutral** | 82 | 516 | 788 |
| **positive** | 19 | 23 | 528 |

`E_seed1` — per class (neg/neu/pos): P=[0.479, 0.982, 0.325] R=[0.967, 0.08, 0.875] F1=[0.64, 0.148, 0.474] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 293 | 0 | 10 |
| **neutral** | 250 | 111 | 1025 |
| **positive** | 69 | 2 | 499 |

`E_seed2` — per class (neg/neu/pos): P=[0.692, 0.917, 0.406] R=[0.386, 0.512, 0.937] F1=[0.496, 0.657, 0.566] support=[303, 1386, 570]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 117 | 36 | 150 |
| **neutral** | 44 | 710 | 632 |
| **positive** | 8 | 28 | 534 |

**Paired test-example bootstrap (2000 resamples; same resampled examples for both conditions; seed-averaged metric)** — conditional on the saved searches/prompts; does NOT include uncertainty from instruction proposal, demonstration sampling or search.

| Comparison | Δ acc (95% CI) | Δ macro-F1 (95% CI) |
|---|---|---|
| B − A | +0.0531 [+0.0434, +0.0633] | +0.0920 [+0.0802, +0.1044] |
| C − A | -0.0229 [-0.0381, -0.0069] | -0.0186 [-0.0398, +0.0030] |
| D − B | +0.0556 [+0.0484, +0.0627] | +0.0549 [+0.0473, +0.0626] |
| E − B | +0.1162 [+0.1027, +0.1307] | +0.0990 [+0.0834, +0.1140] |
| E − D | +0.0607 [+0.0516, +0.0701] | +0.0441 [+0.0335, +0.0546] |
| D − A | +0.1086 [+0.0975, +0.1198] | +0.1470 [+0.1353, +0.1586] |
| E − A | +0.1693 [+0.1536, +0.1861] | +0.1911 [+0.1753, +0.2078] |
| E − C | +0.1923 [+0.1781, +0.2057] | +0.2096 [+0.1928, +0.2264] |

## Selected prompts

| Run | Instruction | #demos | selection macro-F1 | equals B? |
|---|---|---|---|---|
| D_seed0 | I07 | 3 | 0.598 | no |
| E_seed0 | I07 | 3 | 0.616 | no |
| C_seed0 | I00 | 6 | nan | no |
| D_seed1 | I04 | 0 | 0.598 | yes |
| E_seed1 | I04 | 0 | 0.598 | yes |
| C_seed1 | I00 | 6 | nan | no |
| D_seed2 | I04 | 0 | 0.598 | yes |
| E_seed2 | I07 | 3 | 0.605 | no |
| C_seed2 | I00 | 6 | nan | no |
| A | I00 | 0 | nan | no |
| B | I04 | 0 | nan | yes |

## Compute (search; 'nominal' counts every prompt×example scored as if uncached; 'actual' = new forward passes after cache reuse)

| Run | configs | nominal examples | nominal tokens | actual forward examples | wall s |
|---|---|---|---|---|---|
| D_random_seed0 | 60 | 18000 | 4351020 | 17700 | 306.6 |
| E_diverse_seed0 | 60 | 18000 | 4296120 | 17700 | 302.0 |
| D_random_seed1 | 60 | 18000 | 4250220 | 17700 | 313.0 |
| E_diverse_seed1 | 60 | 18000 | 4242720 | 15300 | 268.7 |
| D_random_seed2 | 60 | 18000 | 4391520 | 17700 | 309.1 |
| E_diverse_seed2 | 60 | 18000 | 4254420 | 12900 | 237.3 |

Diversity preprocessing (TF-IDF+SVD+KMeans+selection), reported separately: diversity_preprocessing_seed0: 1.3s; diversity_preprocessing_seed1: 1.2s; diversity_preprocessing_seed2: 1.3s

Instruction generation (separate): {'calls': 22, 'seconds': 9.656667470932007, 'new_tokens': 954}

Final-evaluation compute: {"D_seed0__target": {"forward_examples": 2259, "cache_hits": 0, "tokens": 474921, "forward_seconds": 31.81, "batches": 18, "nominal_examples": 2259, "nominal_tokens": 474921, "wall_seconds": 33.26, "n": 2259}, "A__target": {"forward_examples": 2259, "cache_hits": 0, "tokens": 151884, "forward_seconds": 10.57, "batches": 18, "nominal_examples": 2259, "nominal_tokens": 151884, "wall_seconds": 11.13, "n": 2259}}

Peak GPU memory (search/final): 5.93 / 5.91 GB. Trainable parameters: 0 of 494032768. Answer token lengths: {'negative': 1, 'neutral': 1, 'positive': 1}
