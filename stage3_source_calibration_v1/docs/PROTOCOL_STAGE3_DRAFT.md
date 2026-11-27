# Stage 3 protocol (DRAFT for approval): source-only label-bias calibration of frozen prompts

Status: **draft, nothing executed or frozen.** Proposed directory `stage3_source_calibration_v1/` (own cache, results, tests). Stages 1 and 2 stay read-only; their sha256 are recorded at the start of the stage and re-checked at the end.
Calibration here is an **established-family baseline**, not a claimed novel algorithm.

## 1. Why this stage, and what stage 2 taught us
Stage 2 (contextual calibration from content-free inputs) lowered macro-F1 for every stage-1 selected prompt: q was neutral-heavy (0.59–0.77) while real queries are *under*-predicted as neutral, so the correction pushed the wrong way. A plausible, untested reading is that content-free inputs are semantically neutral, so "uniform on content-free input" is the wrong target when a neutral class exists.
**Disclosure about forking paths:** this stage's design was motivated by having seen stage-2 *target* results. The safeguards are (i) the procedure is fully specified and frozen before any new scoring, (ii) calibrators are fitted only on fresh **source** data, (iii) a never-scored source holdout is the primary confirmatory evidence, (iv) target results are labelled exploratory (Financial PhraseBank was already evaluated and inspected in every earlier stage), (v) no variant may be added after results are seen.

## 2. Research questions (stated before any run)
- **Q1 (source, confirmatory-style):** does fitting a label-bias correction on source data reduce prompt-specific label preference on a fresh source holdout without losing macro-F1?
- **Q2 (transfer, exploratory):** does a correction estimated only on source data change target macro-F1/neutral recall, and in which direction?
- **Q3 (practical):** does a fully source-side pipeline (choose calibrator by source dev) choose well, i.e. is its target outcome no worse than not calibrating?
Negative answers are acceptable and will be reported as such. No claim of improvement is presupposed.

## 3. "Source-only" defined
Allowed: labelled TweetEval examples (fresh splits below), the frozen prompts, the saved stage-1 scores for source-test/target only for the *final application step*. Forbidden for any fitting, selection, tuning or design decision: target text, target labels, target errors or class proportions (including "oracle" target priors — deliberately omitted), source-test labels for fitting. Unlabeled target text is also excluded (that would be transductive adaptation, a different question).
The central, openly stated assumption: calibrators target the **source label prior** (balanced by sampling), which is not the target prior (61% neutral). Whether a source-fitted correction transfers is exactly what Q2 measures; it is not assumed.

## 4. Data (new CSVs, same schema as `data/`, seed 42, provenance in a stage-3 DATASET_README)
From official TweetEval *train*, excluding by id and normalised-text hash everything already used (pool, refine, select, test) and each other:
- `calib_fit.csv` 1500 (500/class): fits calibrators.
- `calib_dev.csv` 900 (300/class): source gate and calibrator selection; never used for fitting.
- `source_holdout_v2.csv` 900 (300/class): **fresh evaluation, scored only after calibrators are fitted and selected**.
Existing `source_test` (900) and `target` (2259) are re-used from saved scores for continuity and the exploratory transfer question; both have been seen before, so the holdout — not source_test — carries the confirmatory weight. Validation: unique ids/hashes, label mapping, zero overlap across all CSVs, exact class counts.

## 5. Calibrators (fully specified; fitted per frozen prompt on `calib_fit` scores s ∈ ℝ³, the summed answer log-likelihoods of the stage-1 scorer)
- **C0 none** (reference).
- **C1 prior matching (bias-only, label-free given the prior):** find b ∈ ℝ³ (gauge Σb=0) minimising the convex F(b) = mean_i log Σ_y exp(s_iy + b_y) − Σ_y π_y b_y with π = uniform; the optimum satisfies mean_i softmax(s_i + b) = π. Prediction argmax(s + b). Solver L-BFGS, tol 1e-10, max 1000 iterations, zero init; non-convergence is a reported failure, not retried with other settings. Uses no labels beyond the declared prior.
- **C2 vector scaling (supervised, source labels):** minimise mean NLL of softmax(a⊙s + b) on `calib_fit` + λ(‖log a‖² + ‖b‖²), a = exp(u), λ = 1e-3 fixed, same solver. Vector scaling is the family cited by Zhao et al. (from Guo et al. 2017). More flexible than C1, so more source-overfit risk.
- **Not included (and why):** stage-2 contextual calibration is reported unchanged as a reference; domain-context calibration (Fei et al., *Mitigating Label Biases for In-context Learning*, arXiv:2305.19148) and Batch Calibration (Zhou et al., arXiv:2309.17249, ICLR 2024) are related work whose exact formulas I have **not verified here**, so they are not claimed or replicated. Possible later stages, each needing its own protocol.
No threshold search, no verbalizer change, no change of the uniform prior, no regularisation search.

## 6. Procedure and order (each step gated)
1. Approve this protocol → freeze config + protocol (sha256 in `logs/config_freeze.sha256`), record stage-1/2 artifact hashes.
2. Build the three new splits; validate; write DATASET_README.
3. Implement; tests (§8); **source-only smoke** (30/class of calib_fit/dev only; no holdout, no target); estimate runtime from smoke throughput (~14 k tokens/s).
4. Score the 8 unique prompts on `calib_fit` and `calib_dev` (≈ 19 k forward passes in total with the holdout; cached incrementally, resumable).
5. Fit C1, C2 per prompt on `calib_fit`; save parameters, convergence info, fit-set bootstrap intervals for b.
6. **Source gate on `calib_dev`:** per prompt and calibrator compute macro-F1, accuracy, per-class recall, predicted-label TV vs gold. Selection rule per prompt: highest dev macro-F1, then accuracy, then order C0<C1<C2; a calibrator "passes the gate" if dev macro-F1 ≥ C0 − 0.01.
7. **Only now** score `source_holdout_v2` (8 prompts) and apply fitted calibrators to the saved `source_test` and `target` scores. Single shot: no refits, no changes after this point.
8. Independent verification, bootstrap, report.

## 7. Evaluation and decision criteria (pre-declared)
Units of evidence are the 8 **unique prompts** (B appears 4 times across D/E seeds; duplicates are not independent evidence). Condition-level (A–E, per seed, mean ± sample SD) tables are still reported with duplicates flagged.
Reported for C0/C1/C2 × holdout/source_test/target: accuracy, macro-F1, per-class P/R/F1/support, labelled 3×3 confusions, predicted-label shares, TV(pred, gold), the descriptive majority reference (explicitly using the observed evaluation distribution).
Intervals: (a) paired test-example bootstrap (2000) for calibrated − uncalibrated, conditional on the saved prompts and fitted calibrators; (b) a **nested bootstrap** (500) that refits C1/C2 on resampled `calib_fit` and re-evaluates on resampled test examples, so calibrator-estimation uncertainty is included. Neither covers instruction-proposal, demonstration-sampling or search uncertainty; no significance claims from three seed means.
Pre-declared reading (not a hypothesis test): **Q1 supported** for a prompt/calibrator if on `source_holdout_v2` TV(pred, gold) decreases and macro-F1 change ≥ −0.01 (CI lower bound reported). **Q2 supported** only if target macro-F1 improves with the CI lower bound > 0 for a majority of unique prompts *and* Q1 holds; target accuracy is read against the 0.614 constant-neutral reference. **Q3** is the target outcome of the selected (prompt, calibrator) per condition vs C0. Any other pattern is reported as mixed/negative. Expectation recorded in advance (so it can be wrong): C1 raises neutral share toward ~1/3 on every dataset, which helps a neutral-starved target only partially because target gold neutral is 61%.
Overhead reported separately: fitting time (expected seconds), extra scoring of the fit/dev/holdout sets, and per-query cost (one vector add; C2 one multiply-add).

## 8. Tests (must pass before the smoke test; exit status shown, not just "100%")
Solver: C1 reaches mean-softmax = π within 1e-6 and is invariant to adding a constant to all scores; planted-bias recovery on synthetic scores (known b recovered within tolerance); C1 is identity-like when the marginal already equals π; C2 NLL ≤ identity NLL on the fit set; both deterministic and invariant to fit-example order; non-convergence surfaces as an error flag. Data/leakage: new splits disjoint by id and text hash from all existing CSVs and each other; fit functions accept scores (and labels only for C2) and have no access path to dev/holdout/test/target (signature + static checks); holdout scored only after calibrator parameters are saved (timestamp/hash check). Reproducibility/bookkeeping: single-vs-batched agreement (tolerance 5e-5); saved stage-1 scores re-read with round-trip float parsing and compared bitwise; cache isolation from `cache/main` and stage 2; cache keys include model revision, scoring version, prompt hash, split file hash, calibrator version; independent verifier recomputes everything from CSVs joined by id and re-checks the original-artifact hashes.

## 9. Risks and limits stated up front
Target transfer rests on an assumption that may simply be false; one model; 8 prompts of which several are duplicates; source and target annotation perspectives differ; source holdout is class-balanced so TV(pred, gold) there rewards matching a uniform prior; the fresh holdout is fresh only for *calibration*, while prompts were tuned on other source data; stage-1/2 knowledge of the target persists. A calibrator that fixes source label preference but does not move target performance is a legitimate, informative negative result.

## 10. Open decisions for you (recommended defaults in brackets)
1. Uniform source prior for C1 [yes, balanced by sampling] vs natural TweetEval prior [no: would change the question].
2. Include C2 (supervised) alongside C1 [yes, as the only secondary]. 
3. Fresh `source_holdout_v2` [yes: it is the only evaluation not already seen].
4. Gate margin 0.01 and λ = 1e-3 are fixed here by judgment, not tuned [accept or change before freezing].
