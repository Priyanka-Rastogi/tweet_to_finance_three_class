# Audit and bug log

Status key: **BUG** = defect that could change or lose results; **PROC** = orchestration/logging defect (no effect on results); **LIMIT** = methodological limitation (not a bug);
**WEAK** = ordinary weak performance (not a bug). Audit date 2026-10-31, run in progress (search seeds 0–2); nothing below invalidated any computed result.

## Confirmed issues

| # | Type | Evidence | Root cause | Fix | Verification | Affected results |
|---|---|---|---|---|---|---|
| 1 | PROC | Evaluation chain and monitors never fired; the smoke-search monitor "expired" although the smoke search had long finished. `ps` showed the wait loop's own bash process looping. | `while pgrep -f "src/search.py"` also matches the waiting shell, whose command line contains that string, so the loop never ends. | Killed the two self-matching loops (my own, pids 15678/23049); `scripts/run_final.sh <pid>` waits with `kill -0 <pid>`. | New chain started against the live search pid; manifest-exists gate and hash gate retained. | None (search untouched; evaluation had not started). |
| 2 | PROC | `logs/search.log` empty for 14+ min although per-run JSONs were being written. | `python -I` ignores `PYTHONUNBUFFERED`; stdout is block-buffered. | `-u` added in `scripts/run_final.sh`; the running search is left alone (restarting would only repeat cached work, and progress is visible in `results/main/search/`). | Evaluate step will log live. | None. |
| 3 | PROC | `pip install datasets==3.2.0` failed (dill conflict). | System pins `dill==0.3.9`. | Not using `datasets`; parquet/archive read via `huggingface_hub` at pinned revisions. | Row counts match dataset cards (2264 raw PhraseBank rows; tweet_eval 45615/2000/12284 before dedupe). | None. |
| 4 | PROC | Project directory vanished mid-session (`/workspace/tweet_to_finance_three_class` → `/workspace/priyanka/tweet_to_finance_three_class`), breaking the venv's absolute paths. | Moved by something other than this work; cause unknown. | User chose to keep the new location; venv rebuilt before any experiment code ran. | All paths in code are relative to the project root. | None; the original path in the spec no longer exists. |
| 5 | LIMIT→fixed pre-run | First smoke run of the instruction stage accepted truncated/markdown proposals (cut at 90 tokens, `**Improved Instruction:**`). | Proposer is a 0.5B model with a 90-token cap. | Two deterministic format filters added **before** the real instruction run, documented in the protocol. | Real run's `proposal_log.jsonl` shows each rejection reason. | Smoke only (smoke outputs deleted). |

## Checks that found no bug (evidence)
- **Label mappings**: both dataset cards' `class_label` metadata parsed and asserted `{0 negative, 1 neutral, 2 positive}` (`prep_data.py`); label_name↔label consistency tested for all 5 CSVs.
- **PhraseBank parsing**: ISO-8859-1, `rsplit('@',1)`, string labels — identical rule to the dataset's legacy loader; 2264 raw rows = card's count; 2259 after removing 5 exact duplicates.
- **Leakage/dup**: zero normalised-text overlap between any pair of the five CSVs; no conflicting labels; unique ids/hashes (`tests/test_data.py`).
- **No target/test data in instruction/demonstration/selection code**: `grep` finds no read of target or test files in `instructions.py`, `demos.py`, `search.py`; proposal log ids ⊂ pool (initial) or refinement set (revisions) (`tests/test_protocol_audit.py`). 
- **Scoring**: label tokenization in context (single tokens 42224/59568/30487, prefix tokens unchanged by appending the answer); manual masked-shift scorer equals HF teacher-forced masked loss (|Δ|<1e-3, test); parameters frozen, 0 trainable, eval mode.
  Numerical agreement measured on 60 selection-set examples (`logs/numerical_agreement.txt`): single-vs-batched max |Δ log-prob| = 4.9e-5 (0-demo) / 3.2e-5 (6-demo), fast-path-vs-general-scorer 0.0 (same batched kernels), an independent unbatched full-vocab forward agrees to ~1e-6; argmax agreement 100%.
  Documented tolerance: 5e-5 absolute log-prob. Consequence: cached scores depend very slightly on batch composition; only near-exact ties could flip, and none is expected to matter.
- **Search protocol (seed 0 so far; re-asserted for all seeds when complete)**: ≤10 unique instructions (8), ≤2 refinement rounds (1 executed), separate refine/selection sets (disjoint ids), D and E have identical (instruction,size,set-index) slots, all 8 instructions represented in both, cfg00 = B zero-demo, demo sets balanced `[0,1,2]*k` fixed order, 6 distinct sets per kind/size, selection rule recomputed from saved metrics equals stored selection.
- **Cache key**: model revision, scoring version, labels, preprocessing config, dtype, and exact prefix token ids; smoke (`cache/smoke`) and full (`cache/main`) caches are separate. Not in the key: transformers/torch version and attention kernel (limitation: a library upgrade would require a new cache name).

## Limitations (not bugs)
- Selection set has 300 examples (SE of accuracy ≈ 0.03); picking the best of 60 configs invites winner's-curse selection; differences among top configs are often within noise.
- One instruction-proposal seed (42) is shared by all three search seeds, so seeds do not capture instruction-pool uncertainty; seeds vary demo sampling, KMeans/SVD seeds and slot assignment only. Bootstrap CIs are conditional on saved prompts.
- B vs A mixes candidate search with error-guided revision; see the lineage analysis in the final report.
- Diverse sets are deterministic functions of KMeans(seed) on a 900-example pool; "error-category" slots use refinement errors of the refinement-best instruction.
- Verbalizer/prior bias is un-calibrated by design; the baseline almost never predicts "neutral" (measured, see report).
- Throughput-probe disclosure: the baseline was scored once on the target before search (see PROTOCOL).

## Not bugs: weak performance
Baseline accuracy ≈0.57 on the source refinement set and ≈0.35 on the target (probe), with "neutral" nearly never predicted; error-guided round 1 produced no gain over the best initial proposal (I04). These are measurements.

## Final verification addendum
- Search complete: six optimizer outputs, manifest sha256 `53397fc6…0673` identical at freeze, at evaluation start (`logs/frozen_manifest_at_eval_start.sha256`) and at verification.
- `pytest tests`: 18 passed, 1 warning, exit status 0 (no skips). Independent `verify_results.py`: 80/80 checks, max |recomputed − saved| = 1.1e-16; ids unique/complete/identical across all 11 prompts for source test (900) and target (2259).
- Repeated prompts (B = D_seed1 = E_seed1 = D_seed2) are scored once via the content-addressed cache; their predictions are identical by construction, which is why final-evaluation forward passes (25,272) are fewer than 22 × n.
