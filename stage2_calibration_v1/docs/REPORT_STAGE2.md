# Stage 2 (calib-v1) report — diagnosis of the stage-1 results and a contextual-calibration baseline

Status: complete and verified (stage-2 independent verifier 136/136; `pytest tests stage2_calibration_v1/tests` → 30 passed, exit 0; all original stage-1 artifacts byte-identical to their start-of-stage sha256).
Exploratory on Financial PhraseBank (already evaluated/inspected). Contextual calibration is an established baseline (Zhao et al., ICML 2021), adapted — not exactly reproduced — and not a claimed novel method.
Everything here is derived from `results/summary_stage2.md`, `results/diagnostics/`, `results/calibration_bias.json`. Per-class P/R/F1/support and all labelled confusion matrices (uncalibrated and calibrated, every unique prompt, both datasets) are in `results/summary_stage2.md`.

## Headline
**Calibration with the predefined procedure did not help; it hurt the prompts that were doing best.** It removed almost all neutral predictions, raising polar-class recall and destroying neutral recall. Macro-F1 fell by ≈0.09 on source and ≈0.05–0.24 on target for B, D and E prompts; for the neutral-starved prompts (A, C) it changed little. Nothing was tuned, no variant was chosen, and the procedure was not modified after seeing results.

## 1. What was confirmed from saved artifacts
Stage-1 A–E results were recomputed from the saved prediction CSVs (independent verifier, 80/80 at stage 1; re-run at stage start). Saved per-example summed log-probabilities (`lp_*`) exist for every test and target example, so uncalibrated scores were reused; calibration only needs q per prompt.
**Reuse audit:** all 8 unique frozen prompts were fully re-scored on source test (900) and target (2259) in a fresh independent cache: max |Δ log-prob| vs saved = 8.9e-16, **0 prediction flips** (25,272 forward passes, 5.1 M tokens, 360 s; cost of verification only).

## 2. Diagnosis of the existing predictions (original stage-1 outputs only)
- **Majority-class reference** (descriptive; uses the observed evaluation distribution, unavailable at deployment): source test (balanced) — any constant prediction gives accuracy 0.333, macro-F1 0.167; target — constant "neutral" gives accuracy **0.614**, macro-F1 0.253. Every stage-1 prompt has *lower* target accuracy than constant-neutral (best: E_seed2 0.602); macro-F1 is far higher.
- **Predicted-label share vs gold** (neg/neu/pos). Source (gold 0.33 each): A 0.57/0.00/0.43; B 0.36/0.21/0.43; D_seed0 0.42/0.26/0.32; C_seed0 0.45/0.07/0.48. Target (gold 0.13/0.61/0.25): A 0.47/0.00/0.53; B 0.27/0.05/0.68; D_seed0 0.13/0.26/0.61; E_seed2 0.08/0.34/0.58. All prompts under-predict neutral, most strongly on the 61%-neutral target.
- **Improved/harmed counts (example ids in `results/diagnostics/changed_examples_by_comparison.csv`):**

| comparison | dataset | changed | improved | harmed | wrong→other wrong | net |
|---|---|---|---|---|---|---|
| A→B | source | 271 | 118 | 97 | 56 | +21 |
| A→B | target | 526 | 132 | 12 | 382 | +120 |
| B→D_seed0 | source | 269 | 99 | 125 | 45 | −26 |
| B→D_seed0 | target | 769 | 520 | 144 | 105 | +376 |
| B→E_seed0 | source / target | 222 / 750 | 85 / 480 | 94 / 151 | 43 / 119 | −9 / +329 |
| B→E_seed2 | source / target | 226 / 960 | 85 / 668 | 108 / 210 | 33 / 82 | −23 / +458 |

B→D_seed1, D_seed2, E_seed1 are the *same prompt* as B (0 changes), so they are not additional evidence.
- **Qualitative diagnostics** (seeded sample, ≤3–4 examples per heuristic cell, keyword-flagged; read by hand; **not quantitative, no annotation procedure**; tweet flag prevalence 71% of source test vs 0% of target; financial-term flag 42% of target). Observations from B on the target: gold-neutral factual sentences containing surface negation ("The sale price was **not** disclosed", "agreed **not** to disclose the price") predicted negative; a gold-neutral contrast sentence ("**However**, the brokers' ratings on the stock differ") predicted negative; gold-neutral reporting of figures ("net sales totaled EUR 25.95 mn, and operating profit EUR 3.88 mn") predicted positive. On source tweets, many errors involve sarcasm, mixed attitude, or arguable gold labels (e.g. "Sergio Busquets is better than Zinedine Zidane", gold neutral). These are consistent with an annotation-perspective mismatch (author sentiment vs investor-oriented neutral reporting) and with lexical-cue reliance, but a handful of reads cannot establish either, and increased neutral predictions alone do not show that label-prior shift explains the stage-1 target gains.

## 3. Calibration as implemented
q = mean over `"N/A"`, `"[MASK]"`, `""` of softmax(summed answer log-likelihoods) in the *same* frozen prompt (only the query text replaced); `calibrated[y] = s[y] − 1.0·log max(q[y], 1e-8)`; lowest-index ties; strength 1.0, nothing searched. Per-prompt q (neg/neu/pos): A 0.23/0.40/0.37; B 0.17/0.69/0.15; D_seed0 0.15/0.72/0.13; E_seed0 0.13/0.73/0.15; E_seed2 0.08/0.77/0.16; C seeds 0.11/0.64/0.25, 0.10/0.59/0.31, 0.08/0.65/0.27. By construction mean(p/q) = [1,1,1] for every prompt (verified numerically) — the content-free average becomes uniform; this is not a statement about real queries. The three content-free inputs disagree strongly with each other (e.g. D_seed0 after correction: `N/A` → 0.72 neutral, `""` → 0.40/0.48 negative/positive), so q is an average of heterogeneous signals.
Calibration overhead is negligible: 24 forward passes (8 prompts × 3 inputs), 4,226 tokens, 0.72 s, plus 0.2 s to adjust 22 prediction files; ordinary inference is unchanged apart from one subtraction per query.

## 4. Results — unique prompts are the primary evidence (macro-F1 / accuracy, uncalibrated → calibrated)
Bootstrap CIs: paired test-example, 2000 resamples, calibrated − uncalibrated, **conditional on the saved prompts/searches** (no search, proposal or demo-sampling uncertainty).

| Prompt (conditions) | Source macro-F1 | Source acc | Target macro-F1 | Target acc |
|---|---|---|---|---|
| A | 0.463 → 0.464 | 0.576 → 0.576 | 0.329 → 0.325 | 0.347 → 0.336 |
| B (= D_seed1, D_seed2, E_seed1) | 0.584 → 0.497 (Δ −0.087 [−0.112, −0.061]) | 0.599 → 0.566 | 0.421 → 0.375 (Δ −0.046 [−0.057, −0.035]) | 0.400 → 0.360 |
| D_seed0 (I07 + 3 random demos) | 0.556 → 0.472 | 0.570 → 0.578 | 0.586 → 0.348 (Δ −0.238 [−0.257, −0.221]) | 0.566 → 0.336 |
| E_seed0 (I07 + 3 diverse demos) | 0.557 → 0.464 | 0.589 → 0.577 | 0.566 → 0.354 (Δ −0.212) | 0.545 → 0.346 |
| E_seed2 (I07 + 3 diverse demos) | 0.567 → 0.472 | 0.573 → 0.576 | 0.573 → 0.360 (Δ −0.213) | 0.602 → 0.356 |
| C_seed0 | 0.488 → 0.463 | 0.558 → 0.566 | 0.360 → 0.351 | 0.351 → 0.346 |
| C_seed1 | 0.462 → 0.467 | 0.547 → 0.581 (Δ +0.034 [+0.014, +0.054]) | 0.293 → 0.344 (Δ +0.051 [+0.031, +0.070]) | 0.310 → 0.333 |
| C_seed2 | 0.466 → 0.461 | 0.539 → 0.570 (Δ +0.031 [+0.012, +0.051]) | 0.279 → 0.300 (Δ +0.021 [+0.003, +0.039]) | 0.309 → 0.310 |

Per condition (as requested; mean ± sample SD over seeds; **D has 2 unique prompts over 3 seeds, E and C have 3, A/B are single deterministic runs; duplicate seeds are not independent**) — source macro-F1 uncal → cal: A 0.463→0.464; B 0.584→0.497; C 0.472±0.014→0.464±0.003; D 0.575±0.016→0.489±0.015; E 0.570±0.014→0.478±0.017. Target macro-F1: A 0.329→0.325; B 0.421→0.375; C 0.311±0.043→0.331±0.028; D 0.476±0.095→0.366±0.016; E 0.520±0.086→0.363±0.011. Per-seed values and accuracy are in `summary_stage2.md`.

## 5. Per-class effects, label preference, source vs target
- **Per class.** Calibration raises negative/positive recall and drops neutral recall for every B/D/E prompt: source neutral recall 0.34→0.10 (B), 0.34→0.02 (D_seed0), 0.23→0.00 (E_seed0), 0.38→0.02 (E_seed2); target neutral recall 0.08→0.01 (B), 0.40→0.02 (D_seed0), 0.51→0.03 (E_seed2). Neutral F1 fell by 0.25–0.37 on source and 0.13–0.59 on target for these prompts; positive F1 rose on source (+0.06 to +0.12 for D/E) and fell on target (−0.02 for B, −0.07 to −0.09 for D/E). After calibration neutral predictions are ≤5.2% of all predictions on source (B; ≤2.1% for the others) and ≤2.1% on target for every prompt. A, which already predicted no neutral, is unchanged.
- **Did it reduce prompt-specific label preference?** Not in the sense that matters. The divergence between predicted and gold label distribution (total variation) *increased* for B, D, E prompts — source 0.12→0.28 (B), 0.09→0.32 (D_seed0), 0.05→0.32 (E_seed2); target 0.56→0.61 (B), 0.36→0.60 (D_seed0), 0.33→0.59 (E_seed2) — and changed only a little for A and C (source 0.26–0.33 → 0.31–0.33; target 0.60–0.67 → 0.60–0.63). It does equalise the content-free average, by construction.
- **Source vs target.** Source test (balanced): accuracy roughly flat for D/E (−0.01 to +0.01) while macro-F1 drops ≈0.09; B loses accuracy (−0.033). Target (61% neutral): suppressing neutral is much costlier: calibrated accuracy is 0.31–0.36 for every prompt, well below constant-neutral (0.614), and the differences between prompts that stage 1 found large (e.g. E_seed2 0.602 vs B 0.400) disappear (calibrated target macro-F1 0.30–0.375 for all 8 prompts).
- **Consistent with label bias?** Partly, with an important mismatch. Uncalibrated predictions clearly deviate from the gold label distribution, so *some* label preference exists. But the content-free input prefers **neutral** (q_neutral 0.59–0.77 for seven of eight prompts), whereas the observed real-input bias is the opposite — **under**-prediction of neutral. Correcting by q therefore pushes in the wrong direction for neutral. A hypothesis (untested here, not established): "N/A", "[MASK]" and "" are semantically neutral/empty, so a neutral answer is arguably *correct* for them and the paper's premise that a content-free input should score uniformly (its worked example is binary Positive/Negative) does not transfer to a task with a neutral class. No causal mechanism is claimed; other explanations (heterogeneity across the three content-free inputs, instruction/chat-format effects of a 0.5B model) are equally untested.

## Negative results and limitations
- The predefined calibration baseline clearly lowered macro-F1 for the four stage-1 *selected* prompts (B, D_seed0, E_seed0, E_seed2) on both datasets (source −0.084 to −0.094; target −0.046 to −0.238; all intervals exclude 0). For the neutral-starved prompts it changed little: A ≈0; C_seed0 −0.025 (source) / −0.009 (target); C_seed1 +0.005 / +0.051; C_seed2 −0.005 / +0.021 (source / target; only the target gains for C seeds 1 and 2 have intervals excluding 0). No prompt gained neutral recall.
- One calibration variant only, by design; no claim that a different content-free design (e.g. task-matched, polar-class-only, or source-estimated priors) would fail or succeed — those would need their own protocol and must not use target labels.
- One model (Qwen2.5-0.5B-Instruct); stage-1's single instruction-proposal seed and three-seed search remain; seeds selecting the same prompt are duplicates (B appears 4 times).
- Bootstrap intervals are conditional on saved prompts; qualitative notes are tiny and heuristic; target remains an already-inspected, exploratory benchmark; the descriptive majority reference uses information a deployed system would not have.
- Process defect found and fixed during this stage (see `docs/BUG_LOG_STAGE2.md`): default pandas float parsing altered stage-1 scores by 1 ulp when reused; no prediction changed (0/22 files differ), the superseded outputs are preserved and the verifier now guards it.

## Next decision
Do not tune calibration against these results. If calibration is pursued, a new protocol should (a) estimate the class prior or bias from **source-only** data or task-matched content-free inputs fixed in advance, (b) treat "neutral" explicitly, and (c) be evaluated first on a source validation split. Alternatively accept that stage-1 target gains from I07 + 3 demonstrations are prompt/label-preference effects and study them with controlled ablations on source data.
