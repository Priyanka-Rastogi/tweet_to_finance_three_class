## Research progress report — tweet → financial-news prompt adaptation (frozen Qwen2.5-0.5B-Instruct, 3 classes)

Status: bounded experiment complete and verified (80/80 independent checks; 18/18 pytest). Experimental comparison, **not** a claimed novel algorithm. No conference paper, no GitHub push.
All numbers below come from `results/main/summary.md`, `summary.json`, `lineage_analysis.md` (auto-generated from saved prediction CSVs). Per-class P/R/F1/support and all labelled 3×3 confusion matrices are in `results/main/summary.md`.

## Setup in one paragraph
Frozen model (0 of 494,032,768 parameters trainable), complete-answer summed log-likelihood over `negative/neutral/positive` (each a single token). Source: TweetEval-sentiment (pool 900 / refine 300 / select 300 / test 900, all class-balanced). Target: Financial PhraseBank `sentences_allagree`, 2259 sentences, natural distribution 303/1386/570 (61% neutral).
Instruction pool: 8 candidates (baseline I00, 5 initial proposals I01–I05, 2 error-guided revisions I06–I07; one refinement round, round 2 not run because gain < 0.005). Search: 60 prompt configurations per seed per optimizer, matched slots for D/E, zero-demo fallback included. Frozen manifest sha256 `53397fc6ca6204b9f710f3955e689e793f9abd2c5d25a5404993510d98b80673` (unchanged through evaluation).

## Main results (macro-F1 / accuracy; **final test scores**, not selection scores)
Source test is class-balanced; target accuracy is dominated by the 61% neutral class and is not comparable with source accuracy.

| Cond | What it is | Source test acc | Source test macro-F1 | Target acc | Target macro-F1 |
|---|---|---|---|---|---|
| A | fixed instruction, 0 demos (once) | 0.576 | 0.463 | 0.347 | 0.329 |
| B | source-selected instruction I04, 0 demos (once) | 0.599 | 0.584 | 0.400 | 0.421 |
| C | fixed instr. + 6 random demos (3 seeds) | 0.548 ± 0.010 | 0.472 ± 0.014 | 0.324 ± 0.024 | 0.311 ± 0.043 |
| D | search, random sets (3 seeds) | 0.589 ± 0.017 | 0.575 ± 0.016 | 0.455 ± 0.096 | 0.476 ± 0.095 |
| E | same search, diverse sets (3 seeds) | 0.587 ± 0.013 | 0.570 ± 0.014 | 0.516 ± 0.105 | 0.520 ± 0.086 |

mean ± **sample** SD (ddof=1) over seeds 0,1,2; A and B are deterministic and evaluated once (no SD).

Per seed (acc / macro-F1) — source test: C 0.558/0.488, 0.547/0.462, 0.539/0.466; D 0.570/0.556, 0.599/0.584, 0.599/0.584; E 0.589/0.557, 0.599/0.584, 0.573/0.567.
Target: C 0.351/0.360, 0.310/0.293, 0.309/0.279; D 0.566/0.586, 0.400/0.421, 0.400/0.421; E 0.545/0.566, 0.400/0.421, 0.602/0.573.

## Selected prompts (frozen before evaluation)
| Seed | D (random) | E (diverse) | C demo ids |
|---|---|---|---|
| 0 | I07 + 3 demos (`tw_train_32316, 30493, 24854`), sel-F1 0.598 | I07 + 3 demos (`13817, 37095, 28764`), sel-F1 0.616 | `42638, 32657, 18478, 24900, 37095, 40039` |
| 1 | I04 + 0 demos (= B), sel-F1 0.598 | I04 + 0 demos (= B), sel-F1 0.598 | see manifest |
| 2 | I04 + 0 demos (= B), sel-F1 0.598 | I07 + 3 demos (`19986, 37095, 07785`), sel-F1 0.605 | see manifest |

**Zero demonstrations were selected in 3 of 6 searches** (D seeds 1, 2; E seed 1). When that happens the output is identical to B by construction (the fallback), not evidence of a benefit; D_seed1/E_seed1/D_seed2 predictions are exactly B's. Where demonstrations were selected, the count was 3 (never 6).
Full instruction texts and demonstration texts: `results/main/frozen_prompt_manifest.json`.

## Source-selection scores versus final test scores (different things)
Selection macro-F1 is on the 300-example selection set used to choose the prompt; it is optimistically biased by selection among 60 configs. Selected prompts lost 0.014–0.059 macro-F1 between selection and the 900-example source test (B 0.014; the three I07+3-demo prompts 0.038–0.059) (D_seed0 0.598→0.556; E_seed0 0.616→0.557; E_seed2 0.605→0.567; B 0.598→0.584). Full table: `lineage_analysis.md`.

## Paired test-example bootstrap (2000 resamples; conditional on the saved prompts/searches)
These intervals reflect test-example sampling only. They do **not** include uncertainty from instruction proposal (one proposal seed), demonstration sampling, or search; three seeds are too few to estimate that. They are not significance claims.

| Comparison | Source test Δacc [95% CI] | Source test Δmacro-F1 | Target Δacc | Target Δmacro-F1 |
|---|---|---|---|---|
| B − A | +0.023 [−0.008, +0.054] | **+0.121** [+0.092, +0.151] | +0.053 [+0.043, +0.063] | +0.092 [+0.080, +0.104] |
| C − A | −0.028 [−0.048, −0.006] | +0.010 [−0.011, +0.032] | −0.023 [−0.038, −0.007] | −0.019 [−0.040, +0.003] |
| D − B | −0.010 [−0.020, +0.001] | −0.009 [−0.020, +0.001] | +0.056 [+0.048, +0.063] | +0.055 [+0.047, +0.063] |
| E − B | −0.012 [−0.030, +0.006] | −0.015 [−0.034, +0.004] | +0.116 [+0.103, +0.131] | +0.099 [+0.083, +0.114] |
| E − D | −0.002 [−0.014, +0.010] | −0.005 [−0.018, +0.007] | +0.061 [+0.052, +0.070] | +0.044 [+0.034, +0.055] |

## Answers to the research questions
1. **Did source-selected instruction choice help (B vs A)?** Yes, on macro-F1, on both domains, by the bootstrap (source +0.12, target +0.09); source accuracy gain is small (+0.023, CI includes 0). The main mechanism is visible in the confusion matrices: A essentially never predicts "neutral" (source neutral recall 0.000; target 0.001 of 1386), while B recovers some (0.34 source, 0.08 target). Target accuracy stays low (0.40) because neutral — 61% of the target — is still mostly mislabelled as negative/positive. **B vs A measures instruction search overall; it does not isolate error-guided refinement.**
2. **Did error-guided revisions help or get selected?** Lineage: B = I04, an *initial proposal*. The two revisions (both round 1, parent I04) were each *worse than their parent* with zero demonstrations on the refinement set (I07 0.559, I06 0.447 vs 0.588) and on the selection set. The refinement stage therefore produced no gain (stop rule fired). However I07 was chosen in 3 of 6 searches, always with 3 demonstrations, by margins of 0.000–0.018 selection macro-F1 over B — within the noise of a 300-example set. So revisions were *selected* but not shown to be *better*; no ablation separates "I07" from "I07 + demos". Honest summary: error-guided refinement has not shown value in this run.
3. **Did diverse selection beat matched random selection (E vs D)?** Not in any sense that survives scrutiny. Matched-slot comparison on the selection set: mean macro-F1 0.467/0.457/0.463 (random) vs 0.465/0.449/0.464 (diverse); diverse won 81 slots, random 87, ties 9 (of 177). Source test: E−D = −0.002 acc, −0.005 macro-F1, CIs straddle 0. The target gap (E−D +0.061 acc) comes almost entirely from **seed 2**, where E's search happened to pick I07+3 demos (selection margin 0.605 vs 0.598) while D's picked B; in seed 0 D beat E on target (0.586 vs 0.566 F1) and in seed 1 they are identical. The bootstrap CI on target is conditional on those saved selections and says nothing about whether that selection would recur.
4. **Selecting whether to include demonstrations:** the search selected zero demos in 3/6 cases. Fixed six random demonstrations (C) was harmful or neutral: below A on accuracy on both domains, and it worsened neutral under-prediction (source neutral recall 0.04–0.08).
5. **Source vs target behaviour.** The I07+3-demo prompts (D_seed0, E_seed0, E_seed2) are *lower* than B on source test macro-F1 (0.556–0.567 vs 0.584) but much *higher* on target (0.566–0.586 vs 0.421), because they predict "neutral" far more (target neutral recall 0.37–0.51 vs 0.08). This is consistent with a label-prior/verbalizer-bias shift that happens to suit a 61%-neutral target; it is not evidence that the prompts understand investor sentiment better, and the selection (source only) could not have anticipated it. Target conclusions are exploratory: Financial PhraseBank was inspected in earlier projects and in a pre-search probe (see PROTOCOL).
6. **Quality vs compute.** Search: 6 runs × 60 configs × 300 examples = 108,000 nominal prompt×example scorings, 25.8 M nominal prompt tokens, 99,000 actual forward passes after cache reuse (24.2 M tokens), 1,737 s wall (≈29 min), peak 5.9 GB GPU. Instruction generation (separate): 22 proposer calls, 954 generated tokens, 9.7 s. Diversity preprocessing (separate): 1.2–1.3 s per seed (TF-IDF+SVD+KMeans+selection) — negligible. Final evaluation: 22 runs, 25,272 forward passes after content-addressed reuse (identical prompts, e.g. B = D_seed1 = E_seed1 = D_seed2, are scored once), 5.1 M tokens, ≈367 s. Measured inference cost on the target (2259 queries): A used 152 k prompt tokens, D_seed0 (I07 + 3 demos) used 475 k, i.e. about 3.1× A. The cheapest large gain was A→B (zero extra inference demos); further demonstration search cost 29 min of compute for source-test changes that are ≤ 0 and target changes that are large but selection-lucky.

## Negative results and limitations
- Baseline A is weak: 0.576 source-test accuracy (macro-F1 0.463) and 0.347 target accuracy (macro-F1 0.329) with no neutral predictions — measured, no range assumed or enforced. Even the best prompt reaches only 0.60 on source test.
- Error-guided refinement: no gain, one round only; revisions did not beat their parent.
- Diverse ≠ better than random on source selection or source test; target difference is one seed.
- Three seeds, one instruction-proposal seed (42), a 0.5B proposer that often writes poor instructions (I05 scores 0.17 macro-F1), 300-example selection set (SE ≈ 0.03) → winner's-curse selection; selected prompts dropped 0.014–0.059 macro-F1 from selection to test.
- D/E include the zero-demo fallback, so seeds 1–2 contain B repeats; mean ± SD over seeds mixes B-repeats with selected-demo prompts, hence the large SDs on target (0.09–0.10).
- No calibration or verbalizer-bias correction (by design); label-prior effects dominate the target results.
- Annotation-perspective mismatch (author sentiment vs investor-oriented) is confounded with domain shift; not separable here.
- Weak verification caveat: scoring agreement is within 5e-5 log-prob across batch shapes, not bitwise.

## Deviations and unresolved issues
- **Project path.** Requested: `/workspace/tweet_to_finance_three_class`. Actual: `/workspace/priyanka/tweet_to_finance_three_class`. The directory was moved during the session by something other than this work (cause unknown); the user chose to keep the new location, and the active project was not moved back. All code uses project-relative paths.
- A pre-search throughput probe scored the target once (disclosed in PROTOCOL).
- Orchestration bugs (self-matching `pgrep` wait loops, buffered logs) are in `docs/BUG_LOG.md`; none affected results.

## Next decision
Do not enlarge this search. A more informative next step would be (a) ablate I07 with and without demonstrations and I04 with the same 3 demos on source data to see whether revisions or demonstrations matter, (b) repeat instruction proposal with multiple proposal seeds so instruction-pool variance is measured, (c) a larger selection set, (d) a calibration baseline (e.g., contextual/prior calibration of label scores) since label-prior bias, not language understanding, appears to drive the target differences.
