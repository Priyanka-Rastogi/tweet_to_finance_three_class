# Results summary (auto-generated from saved files)


## source_test  (n=30; class-balanced 300/300/300)

| Cond | Seeds (acc / macro-F1) | Mean acc ± sd | Mean macro-F1 ± sd |
|---|---|---|---|
| A | 0.600/0.489 | 0.6000 ± n/a (deterministic, single run) | 0.4889 ± n/a (deterministic, single run) |
| B | 0.567/0.505 | 0.5667 ± n/a (deterministic, single run) | 0.5051 ± n/a (deterministic, single run) |
| C | 0.533/0.447; 0.533/0.437; 0.467/0.381 | 0.5111 ± 0.0385 | 0.4216 ± 0.0356 |
| D | 0.600/0.578; 0.633/0.589; 0.567/0.505 | 0.6000 ± 0.0333 | 0.5574 ± 0.0457 |
| E | 0.567/0.505; 0.533/0.509; 0.567/0.505 | 0.5556 ± 0.0192 | 0.5062 ± 0.0020 |

**Per-class P / R / F1 / support and confusion matrices** (rows = gold, cols = predicted; order negative, neutral, positive)


`A` — per class (neg/neu/pos): P=[0.5, 0.0, 0.8] R=[1.0, 0.0, 0.8] F1=[0.667, 0.0, 0.8] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 8 | 0 | 2 |
| **positive** | 2 | 0 | 8 |

`B` — per class (neg/neu/pos): P=[0.588, 0.25, 0.667] R=[1.0, 0.1, 0.6] F1=[0.741, 0.143, 0.632] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 6 | 1 | 3 |
| **positive** | 1 | 3 | 6 |

`C_seed0` — per class (neg/neu/pos): P=[0.625, 0.0, 0.545] R=[1.0, 0.0, 0.6] F1=[0.769, 0.0, 0.571] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 5 | 0 | 5 |
| **positive** | 1 | 3 | 6 |

`C_seed1` — per class (neg/neu/pos): P=[0.615, 0.0, 0.5] R=[0.8, 0.0, 0.8] F1=[0.696, 0.0, 0.615] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 8 | 0 | 2 |
| **neutral** | 4 | 0 | 6 |
| **positive** | 1 | 1 | 8 |

`C_seed2` — per class (neg/neu/pos): P=[0.545, 0.0, 0.444] R=[0.6, 0.0, 0.8] F1=[0.571, 0.0, 0.571] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 6 | 0 | 4 |
| **neutral** | 4 | 0 | 6 |
| **positive** | 1 | 1 | 8 |

`D_seed0` — per class (neg/neu/pos): P=[0.556, 0.429, 1.0] R=[1.0, 0.3, 0.5] F1=[0.714, 0.353, 0.667] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 7 | 3 | 0 |
| **positive** | 1 | 4 | 5 |

`D_seed1` — per class (neg/neu/pos): P=[0.6, 0.5, 0.727] R=[0.9, 0.2, 0.8] F1=[0.72, 0.286, 0.762] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 9 | 1 | 0 |
| **neutral** | 5 | 2 | 3 |
| **positive** | 1 | 1 | 8 |

`D_seed2` — per class (neg/neu/pos): P=[0.588, 0.25, 0.667] R=[1.0, 0.1, 0.6] F1=[0.741, 0.143, 0.632] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 6 | 1 | 3 |
| **positive** | 1 | 3 | 6 |

`E_seed0` — per class (neg/neu/pos): P=[0.588, 0.25, 0.667] R=[1.0, 0.1, 0.6] F1=[0.741, 0.143, 0.632] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 6 | 1 | 3 |
| **positive** | 1 | 3 | 6 |

`E_seed1` — per class (neg/neu/pos): P=[0.562, 0.375, 0.667] R=[0.9, 0.3, 0.4] F1=[0.692, 0.333, 0.5] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 9 | 0 | 1 |
| **neutral** | 6 | 3 | 1 |
| **positive** | 1 | 5 | 4 |

`E_seed2` — per class (neg/neu/pos): P=[0.588, 0.25, 0.667] R=[1.0, 0.1, 0.6] F1=[0.741, 0.143, 0.632] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 6 | 1 | 3 |
| **positive** | 1 | 3 | 6 |

**Paired test-example bootstrap (2000 resamples; same resampled examples for both conditions; seed-averaged metric)** — conditional on the saved searches/prompts; does NOT include uncertainty from instruction proposal, demonstration sampling or search.

| Comparison | Δ acc (95% CI) | Δ macro-F1 (95% CI) |
|---|---|---|
| B − A | -0.0326 [-0.1333, +0.0667] | +0.0120 [-0.0960, +0.1399] |
| C − A | -0.0882 [-0.1556, -0.0333] | -0.0676 [-0.1326, -0.0099] |
| D − B | +0.0345 [-0.0444, +0.1111] | +0.0533 [-0.0467, +0.1540] |
| E − B | -0.0103 [-0.0556, +0.0333] | +0.0013 [-0.0488, +0.0524] |
| E − D | -0.0448 [-0.1000, +0.0111] | -0.0520 [-0.1202, +0.0211] |
| D − A | +0.0020 [-0.0889, +0.1111] | +0.0653 [-0.0508, +0.1782] |
| E − A | -0.0428 [-0.1667, +0.0778] | +0.0133 [-0.0995, +0.1391] |
| E − C | +0.0453 [-0.0778, +0.1667] | +0.0809 [-0.0271, +0.2091] |

## target  (n=30; natural class distribution)

| Cond | Seeds (acc / macro-F1) | Mean acc ± sd | Mean macro-F1 ± sd |
|---|---|---|---|
| A | 0.600/0.481 | 0.6000 ± n/a (deterministic, single run) | 0.4808 ± n/a (deterministic, single run) |
| B | 0.733/0.675 | 0.7333 ± n/a (deterministic, single run) | 0.6755 ± n/a (deterministic, single run) |
| C | 0.600/0.543; 0.467/0.376; 0.500/0.413 | 0.5222 ± 0.0694 | 0.4439 ± 0.0881 |
| D | 0.767/0.770; 0.700/0.681; 0.733/0.675 | 0.7333 ± 0.0333 | 0.7087 ± 0.0530 |
| E | 0.733/0.675; 0.733/0.741; 0.733/0.675 | 0.7333 ± 0.0000 | 0.6972 ± 0.0377 |

**Per-class P / R / F1 / support and confusion matrices** (rows = gold, cols = predicted; order negative, neutral, positive)


`A` — per class (neg/neu/pos): P=[0.643, 0.0, 0.562] R=[0.9, 0.0, 0.9] F1=[0.75, 0.0, 0.692] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 9 | 0 | 1 |
| **neutral** | 4 | 0 | 6 |
| **positive** | 1 | 0 | 9 |

`B` — per class (neg/neu/pos): P=[0.909, 1.0, 0.588] R=[1.0, 0.2, 1.0] F1=[0.952, 0.333, 0.741] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 1 | 2 | 7 |
| **positive** | 0 | 0 | 10 |

`C_seed0` — per class (neg/neu/pos): P=[1.0, 1.0, 0.455] R=[0.7, 0.1, 1.0] F1=[0.824, 0.182, 0.625] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 7 | 0 | 3 |
| **neutral** | 0 | 1 | 9 |
| **positive** | 0 | 0 | 10 |

`C_seed1` — per class (neg/neu/pos): P=[1.0, 0.0, 0.385] R=[0.4, 0.0, 1.0] F1=[0.571, 0.0, 0.556] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 4 | 0 | 6 |
| **neutral** | 0 | 0 | 10 |
| **positive** | 0 | 0 | 10 |

`C_seed2` — per class (neg/neu/pos): P=[1.0, 0.0, 0.4] R=[0.5, 0.0, 1.0] F1=[0.667, 0.0, 0.571] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 5 | 0 | 5 |
| **neutral** | 0 | 0 | 10 |
| **positive** | 0 | 0 | 10 |

`D_seed0` — per class (neg/neu/pos): P=[1.0, 0.75, 0.615] R=[0.9, 0.6, 0.8] F1=[0.947, 0.667, 0.696] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 9 | 0 | 1 |
| **neutral** | 0 | 6 | 4 |
| **positive** | 0 | 2 | 8 |

`D_seed1` — per class (neg/neu/pos): P=[1.0, 0.75, 0.529] R=[0.9, 0.3, 0.9] F1=[0.947, 0.429, 0.667] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 9 | 0 | 1 |
| **neutral** | 0 | 3 | 7 |
| **positive** | 0 | 1 | 9 |

`D_seed2` — per class (neg/neu/pos): P=[0.909, 1.0, 0.588] R=[1.0, 0.2, 1.0] F1=[0.952, 0.333, 0.741] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 1 | 2 | 7 |
| **positive** | 0 | 0 | 10 |

`E_seed0` — per class (neg/neu/pos): P=[0.909, 1.0, 0.588] R=[1.0, 0.2, 1.0] F1=[0.952, 0.333, 0.741] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 1 | 2 | 7 |
| **positive** | 0 | 0 | 10 |

`E_seed1` — per class (neg/neu/pos): P=[1.0, 0.75, 0.571] R=[0.8, 0.6, 0.8] F1=[0.889, 0.667, 0.667] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 8 | 0 | 2 |
| **neutral** | 0 | 6 | 4 |
| **positive** | 0 | 2 | 8 |

`E_seed2` — per class (neg/neu/pos): P=[0.909, 1.0, 0.588] R=[1.0, 0.2, 1.0] F1=[0.952, 0.333, 0.741] support=[10, 10, 10]

| gold \ pred | negative | neutral | positive |
|---|---|---|---|
| **negative** | 10 | 0 | 0 |
| **neutral** | 1 | 2 | 7 |
| **positive** | 0 | 0 | 10 |

**Paired test-example bootstrap (2000 resamples; same resampled examples for both conditions; seed-averaged metric)** — conditional on the saved searches/prompts; does NOT include uncertainty from instruction proposal, demonstration sampling or search.

| Comparison | Δ acc (95% CI) | Δ macro-F1 (95% CI) |
|---|---|---|
| B − A | +0.1311 [+0.0333, +0.2667] | +0.1878 [+0.0335, +0.3481] |
| C − A | -0.0779 [-0.2111, +0.0444] | -0.0398 [-0.1616, +0.0895] |
| D − B | +0.0002 [-0.1000, +0.1000] | +0.0351 [-0.0776, +0.1498] |
| E − B | +0.0002 [-0.0667, +0.0667] | +0.0224 [-0.0585, +0.0928] |
| E − D | -0.0000 [-0.0556, +0.0667] | -0.0126 [-0.0829, +0.0575] |
| D − A | +0.1313 [+0.0222, +0.2556] | +0.2229 [+0.0985, +0.3414] |
| E − A | +0.1313 [+0.0333, +0.2556] | +0.2103 [+0.0893, +0.3358] |
| E − C | +0.2092 [+0.0889, +0.3444] | +0.2501 [+0.1124, +0.3947] |

## Selected prompts

| Run | Instruction | #demos | selection macro-F1 | equals B? |
|---|---|---|---|---|
| D_seed0 | I09 | 6 | 0.694 | no |
| E_seed0 | I04 | 0 | 0.663 | yes |
| C_seed0 | I00 | 6 | nan | no |
| D_seed1 | I09 | 6 | 0.691 | no |
| E_seed1 | I04 | 6 | 0.668 | no |
| C_seed1 | I00 | 6 | nan | no |
| D_seed2 | I04 | 0 | 0.663 | yes |
| E_seed2 | I04 | 0 | 0.663 | yes |
| C_seed2 | I00 | 6 | nan | no |
| A | I00 | 0 | nan | no |
| B | I04 | 0 | nan | yes |

## Compute (search; 'nominal' counts every prompt×example scored as if uncached; 'actual' = new forward passes after cache reuse)

| Run | configs | nominal examples | nominal tokens | actual forward examples | wall s |
|---|---|---|---|---|---|
| D_random_seed0 | 60 | 1800 | 453030 | 1770 | 34.4 |
| E_diverse_seed0 | 60 | 1800 | 452250 | 1770 | 34.3 |
| D_random_seed1 | 60 | 1800 | 458430 | 1770 | 34.6 |
| E_diverse_seed1 | 60 | 1800 | 453870 | 1530 | 30.5 |
| D_random_seed2 | 60 | 1800 | 452730 | 1770 | 34.2 |
| E_diverse_seed2 | 60 | 1800 | 446550 | 1440 | 28.8 |

Diversity preprocessing (TF-IDF+SVD+KMeans+selection), reported separately: diversity_preprocessing_seed0: 1.3s; diversity_preprocessing_seed1: 1.2s; diversity_preprocessing_seed2: 1.2s

Instruction generation (separate): {'calls': 24, 'seconds': 11.659708976745605, 'new_tokens': 1145}

Final-evaluation compute: {"D_seed0__target": {"forward_examples": 30, "cache_hits": 0, "tokens": 9760, "forward_seconds": 0.73, "batches": 1, "nominal_examples": 30, "nominal_tokens": 9760, "wall_seconds": 0.76, "n": 30}, "A__target": {"forward_examples": 30, "cache_hits": 0, "tokens": 2470, "forward_seconds": 0.24, "batches": 1, "nominal_examples": 30, "nominal_tokens": 2470, "wall_seconds": 0.25, "n": 30}}

Peak GPU memory (search/final): 3.66 / 3.12 GB. Trainable parameters: 0 of 494032768. Answer token lengths: {'negative': 1, 'neutral': 1, 'positive': 1}
