# Stage 2 protocol (calib-v1): diagnosis of existing results + one predefined label-bias calibration baseline

Written before any new evaluation. Lives in `stage2_calibration_v1/`; the completed experiment (`results/main`, `docs/`, `src/`, `configs/`, `cache/main`, `data/`) is read-only here.
SHA-256 of every original artifact was recorded at the start in `original_artifacts_sha256.txt` and is re-checked at the end of the stage.

## Status of the target and the nature of this stage
- **Financial PhraseBank has already been evaluated and inspected** (previous projects, the pre-search probe, and the full stage-1 evaluation with per-class results and confusion matrices). This stage is **exploratory on that target**; nothing here is fresh confirmation.
- **Target labels and target errors must not determine calibration parameters, prompt changes or model selection.** Calibration has no fitted parameters: q is estimated only from content-free inputs; strength, epsilon and the content-free list are fixed here. No threshold is tuned, no target class proportion is estimated, verbalizers are unchanged.
- **Contextual calibration is an established baseline (Zhao, Wallace, Feng, Klein, Singh, "Calibrate Before Use: Improving Few-Shot Performance of Language Models", ICML 2021, arXiv:2102.09690), not a claimed novel algorithm.**
- Target-error inspection (qualitative samples) is done on the ORIGINAL predictions only, after this configuration is frozen (config sha256 recorded in `logs/config_freeze.sha256`), and cannot feed back into the procedure.

## Method as in the paper (read from the paper's text, §5)
p̂ = the probabilities associated with the label names, renormalized to one; calibrated prediction = argmax(W p̂ + b) with `W = diag(p̂_cf)^-1`, `b = 0`; p̂_cf = the average of the probabilities for three content-free inputs `"N/A"`, `"[MASK]"`, `""`, each placed as the test input in the *same* prompt (same training examples/format). The paper notes the goal is "distinct from statistical calibration" (aligning confidence with accuracy). For generation-style tasks they calibrate only the first output token.

## Adaptation to this project's complete-answer scorer (an adaptation, not an exact reproduction)
- Per frozen prompt (instruction, demonstrations and their order, chat template, `Text: …\nSentiment:` wrapper, truncation policy unchanged) replace **only the query text** with each content-free input, and obtain the three summed answer-token log-likelihoods with the existing verified scorer (`src/scoring.py`, unchanged).
- Convert each 3-vector to probabilities with a numerically stable softmax **over the three permitted answer strings**; average the three probability vectors → prompt-specific bias vector q (all content-free scores and q are saved).
- For an actual query with scores s: `calibrated_score[y] = s[y] − 1.0·log(max(q[y], 1e-8))`; prediction = argmax with the original deterministic tie rule (lowest index: negative < neutral < positive).
- Equivalence to the paper: dividing probabilities by q and taking the argmax equals subtracting log q from log-probabilities and taking the argmax (the shared softmax normaliser does not change the argmax). Because each label is a **single token** in context (ids 42224 / 59568 / 30487), the complete-answer sum equals the paper's first-token label probability. Differences that remain: Qwen2.5-0.5B-Instruct with a chat template vs GPT-3/GPT-2 base prompts; our prompts include instructions; q is estimated per frozen prompt.
- Normalising over three answer strings makes q a *relative* label preference of that prompt on content-free input; it is not a guarantee of calibrated real-world confidence. Calibration here targets prompt-specific label preference, not statistical calibration.

## Data and conditions (no new search of any kind)
Only the frozen A–E prompts (`results/main/frozen_prompt_manifest.json`, hash-checked) and the identical source-test (900, balanced) and target (2259, natural) memberships. Identical prompts are computed once (A; B = D_seed1 = E_seed1 = D_seed2; C×3; D_seed0; E_seed0; E_seed2 → 8 unique prompts) and then reported for all 11 conditions. Seeds that selected identical prompts are **not independent prediction evidence**; per-condition mean ± SD is shown as requested but unique-prompt results are the primary evidence.
Not done: instruction generation/revision, demonstration search, new models/datasets, more seeds, larger budgets, choosing a "best" calibration variant, modifying calibration after seeing test scores.

## Reuse and reproduction
Saved summed log-probabilities for every test/target example are in the original prediction CSVs (`lp_negative, lp_neutral, lp_positive`); calibrated predictions apply `− log q` to them (the model/scoring policy is identical, so they are compatible). To confirm that this reuse is legitimate, **all 8 unique prompts are fully re-scored on source-test and target with a fresh stage-2 cache** and compared to the saved scores (max |Δ log-prob| and prediction flips are reported; stage-1's documented tolerance is 5e-5). The saved scores define the uncalibrated baseline so that calibrated-vs-uncalibrated comparisons are exactly paired.
Estimated runtime: stage 1's final evaluation scored these prompts at ≈14.8 k tokens/s (≈5.1 M tokens, ≈6 min); calibration itself adds 8 prompts × 3 tiny forward passes.

## Verification, metrics, uncertainty
Independent recomputation of every metric from saved prediction CSVs joined to the data CSVs by stable id (no import of the scoring or analysis code), completeness/duplicate checks across all conditions, hash check of original artifacts. Metrics: accuracy, macro-F1, per-class P/R/F1/support, labelled 3×3 confusion (rows gold, columns predicted), predicted-label distribution, and a descriptive divergence (total variation) between predicted and gold label distributions as a measure of residual label preference.
Paired test-example bootstrap (2000 resamples) for calibrated − uncalibrated per unique prompt and for seed-averaged conditions; **conditional on the saved prompts/searches**, not capturing uncertainty from instruction proposal, demonstration sampling or search.
Majority-class reference (descriptive only, uses the observed evaluation distribution — a quantity not available to a real deployment): on balanced source-test every constant prediction scores 1/3 accuracy; on target the constant "neutral" prediction scores the neutral share.
Qualitative error categories (negation, mixed sentiment, factual/neutral statements, tweet-specific language, financial vs everyday sentiment) come from keyword heuristics plus reading a seeded sample; they are **qualitative diagnostics, not quantitative claims** (no documented annotation procedure). Increased neutral predictions alone do not establish that label-prior shift explains results.

## Overhead accounting
Calibration overhead (content-free forward passes, softmax/average, subtraction) is reported separately from ordinary inference (which is unchanged) and from the audit re-scoring.
