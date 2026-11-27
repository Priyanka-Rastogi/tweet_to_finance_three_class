# Frozen experiment protocol (tweet → financial news, three-class, frozen Qwen2.5-0.5B-Instruct)

Written before the demonstration search and before any final (source-test / target) evaluation of selected prompts. Machine-readable parts: `configs/*.yaml`.
This is an **experimental comparison, not a claimed novel algorithm**. No fine-tuning, LoRA, soft prompts or weight updates; trainable parameters are asserted to be 0.

## Environment (inspected)
NVIDIA B200 exposed as one MIG slice (1g.45gb, ~47 GB visible), driver 570.124.06 / CUDA 12.8, 224 CPU threads, ~2 TB RAM, ~346 GB free disk, Python 3.12.3,
torch 2.7.0a0 (NVIDIA build), transformers 4.46.3 (pinned in a project venv). No `AGENTS.md` exists on the machine. No earlier project directories or model/dataset caches exist at
`/workspace` (only an empty `/workspace/priyanka`), so nothing was reused; the project caches under `cache/` are independent. The project directory was moved during the session
by something other than this work, from `/workspace/tweet_to_finance_three_class` to `/workspace/priyanka/tweet_to_finance_three_class`; the user chose to keep the new location.
Model revision `7ae557604adf67be50417f59c2c2f167def9a775`, official tokenizer + chat template (no Qwen3-specific `enable_thinking` argument is used).

## Scoring (`configs/model.yaml`, `src/scoring.py`)
Prompt = chat template with `system = instruction`, `user = [demos "Text: …\nSentiment: <label>\n\n"]… + "Text: <query>\nSentiment:"`, generation prompt, then the answer.
Score(label) = **sum** of answer-token log-probabilities over the label's tokens (closing `<|im_end|>` not scored); prediction = argmax; exact ties → lowest index (negative<neutral<positive).
Each label is a single token in context (verified: ids 42224/59568/30487), so summed = first-token log-prob; the general multi-token masked scorer is retained and tested equal to the single-forward fast path.
Verbalizer bias: the three words differ in token frequency/prior probability and no calibration is applied; a strong prior toward one label is a possible, un-corrected failure mode and is reported, not removed.
Truncation/context policy (all conditions): newlines→spaces; query text ≤128 tokens, each demo text ≤64 tokens, instruction ≤160 tokens (truncation by first tokens). Full text stays in CSVs.
fp32, TF32 off. Caches are content-addressed (model revision + scoring version + labels + preprocessing + exact prefix token ids); smoke and main caches/results are separate.

## Stage 1 — instructions (`src/instructions.py`)
Baseline I00: "Classify the sentiment of the text as exactly one of: negative, neutral, positive." Up to 5 more candidates proposed by the same frozen Qwen (sampled, T=0.8, top-p 0.95, ≤90 new tokens, seed 42)
from source-pool examples only, domain-neutral; rejected by deterministic filters (length 8–90 words, must name all three labels, no finance/business words, no newline/markdown, must end in terminal punctuation, no duplicate).
Error-guided refinement: score all candidates on the refinement set; take the best by the selection rule; the two largest gold→predicted confusion cells and up to 4 highest-confidence errors each (refinement-set texts only)
are shown to the proposer for 2 revisions/round; ≤2 rounds, ≤10 unique instructions in total; stop if refinement macro-F1 gain < 0.005, no valid revision, or the cap is reached. Every proposal, rejection reason, score and stopping decision is logged (`proposal_log.jsonl`).
The separate selection set then chooses B among all candidates (no revisions from selection errors).
**Selection rule everywhere:** higher selection macro-F1 → higher selection accuracy → fewer prompt tokens (instruction + demos + scaffold, empty query) → lower stable id.

## Stage 2 — demonstrations and search (`src/demos.py`, `src/search.py`)
Demonstrations only from `source_pool.csv`; class-balanced; fixed class-interleaved order (no ordering search). Size 3 (1/class) and size 6 (2/class); **6 candidate sets per size per seed** (12 per seed per method).
Random: seeded sampling without replacement, distinct sets. Diverse: lowercase, URL/@user/# normalised TF-IDF (1–2 grams, min_df 2, sublinear) → 50-d SVD → per-class KMeans (k=12, seed) → medoids ordered by cluster size;
set j uses the j-th largest cluster's medoid as first item (j=0,1,2) or the pool item most similar (mean TF-IDF cosine) to that gold class's refinement-set errors of the refinement-best instruction (j=3,4,5; "error-category" slots),
and for size 6 adds the medoid farthest (cosine) from the first. Examples are never excluded for being mispredicted by the model. Preprocessing time is recorded separately.
**Budget (fixed before running):** 60 prompt configurations per seed per optimizer = B with zero demonstrations (cfg00; counts toward the cap even though its score is cache-reused) + 59 (instruction, size, set-index) slots.
59 slots are split as evenly as possible over all instructions (each instruction gets ⌊59/n⌋ or +1, extra instructions chosen by seeded rng), each instruction's slots are drawn without replacement from the 12 (size, index) slots.
**D and E use identical slot assignments** (same instructions, sizes, indices; only the demonstration source differs) and identical instruction pool, so budgets are matched. Both include B/zero-demo, so a selected output may equal B;
that is a valid outcome and is not evidence of a benefit. Condition C = baseline instruction + the first random balanced six-set of the seed (no selection). A and B are deterministic and evaluated once; seeds 0,1,2 for C/D/E. Data memberships fixed.

## Stage 3 — freeze and final evaluation (`src/evaluate.py`)
`results/main/frozen_prompt_manifest.json` (+ sha256) is written at the end of search; evaluation refuses to run if the hash differs. Identical source-test (900, balanced) and target (2259, natural) examples for every condition.
Metrics: accuracy, macro-F1, per-class P/R/F1/support, 3×3 confusion (rows gold, cols predicted; order negative, neutral, positive); mean ± **sample** SD (ddof=1) over seeds for C/D/E.
`src/verify_results.py` recomputes everything independently from prediction CSVs joined by id and checks completeness. `src/analyze.py` computes paired test-example bootstrap CIs (2000 resamples, same resampled examples for both conditions, metric averaged over seeds);
these are conditional on the saved prompts/searches and do **not** capture uncertainty from instruction proposal, demo sampling or search. Three seed means alone are not used to claim significance.

## Disclosures
- A one-off throughput probe (before any search) scored the refinement and **target** sets with I00 and with zero / six non-selected demonstrations (first two pool examples per class). It was used only for timing and the sanity that scoring works; no design choice depended on its accuracy.
  Because the probe saw target accuracy for the baseline, the baseline target number is not a blind pre-registration. Financial PhraseBank was also inspected in earlier projects.
- The instruction stage (stage 1) was executed before this document was finalised; it uses only source data. A first smoke run of it revealed unfinished/markdown proposals, after which two format filters were added (documented above) before the real run.
- No baseline accuracy range is assumed; whatever is measured is reported.

## Path note (added after the run)
The spec requested `/workspace/tweet_to_finance_three_class`. The project actually lives at `/workspace/priyanka/tweet_to_finance_three_class` (moved during the session by something other than this work; the user chose to keep it there). The project was not moved back while active. All paths in code are project-relative.
