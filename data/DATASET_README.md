# Dataset documentation

All CSVs: UTF-8, columns `id,text,original_label,label,label_name,domain,original_split,text_hash`. Seed 42. Built by `src/prep_data.py`
(config `configs/data.yaml`); validation counts in `data/data_report.json`. Full text is preserved in the CSVs; truncation happens only inside the
scoring code (`configs/model.yaml`).

## Label normalisation (verified, not assumed)
Both dataset cards' `class_label` metadata were parsed at the pinned revisions and both state `0=negative, 1=neutral, 2=positive`
(the script asserts this). `original_label` = the dataset's own integer id; `label` = our normalised id (0 negative, 1 neutral, 2 positive);
`label_name` is cross-checked against `label` for every row. No class merging, no neutral removal, no manufactured labels.

## Source: cardiffnlp/tweet_eval, config `sentiment`
- Revision `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`; files `sentiment/{train,validation,test}-00000-of-00001.parquet`.
- Licence: dataset-card metadata says `unknown`; the card's licensing section lists the Sentiment subset as Creative Commons Attribution 3.0 Unported.
- Citations (as given on the dataset card): Barbieri et al., *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*, Findings of EMNLP 2020;
  Rosenthal, Farra, Nakov, *SemEval-2017 Task 4: Sentiment Analysis in Twitter*, SemEval-2017, pp. 502-518.
- Cleaning: empty texts removed (0); any normalised text (lower-cased, whitespace-collapsed, sha1) occurring in more than one official split, or with conflicting labels, is dropped from all splits; remaining within-split duplicates keep the first id.
  Counts are in `data_report.json` (`tweet_eval_dedup`).
- Sampling (class-balanced, without replacement, seed 42):

| File | Official split | n | per class (neg/neu/pos) |
|---|---|---|---|
| `source_pool.csv` (candidate/proposal pool; demonstrations come only from here) | train | 900 | 300/300/300 |
| `source_refine.csv` (error-guided refinement) | validation | 300 | 100/100/100 |
| `source_select.csv` (selection; disjoint from refine) | validation | 300 | 100/100/100 |
| `source_test.csv` | test | 900 | 300/300/300 |

No class lacked examples, so no reduced balanced count was needed (validation has ≥200 per class after de-duplication).

## Target: takala/financial_phrasebank, config `sentences_allagree`
- Revision `8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964`. The card's legacy loading script (`financial_phrasebank.py`) cannot run under current `datasets`,
  so the original archive `data/FinancialPhraseBank-v1.0.zip` was parsed directly: member `FinancialPhraseBank-v1.0/Sentences_AllAgree.txt`, decoded as ISO-8859-1
  (the encoding the legacy loader uses; the file is not valid UTF-8), one example per line split with `rsplit("@", 1)` into sentence and the string label (`negative|neutral|positive`),
  exactly as the legacy loader does. String labels were mapped through the verified README metadata. Raw rows: 2264 (matches the card's `num_examples`).
- 5 within-file duplicate sentences removed -> **2259** examples: negative 303, neutral 1386, positive 570 (natural distribution, ~13.4% / 61.4% / 25.2%).
  `original_split` is `train` because the dataset exposes a single split; `id = fpb_<line index>`.
- Licence: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (card metadata `cc-by-nc-sa-3.0`; archive `License.txt`). Commercial use requires contacting the authors.
- Citation (dataset card): Malo, Sinha, Korhonen, Wallenius, Takala, *Good debt or bad debt: Detecting semantic orientations in economic texts*, JASIST 65, 2014.
- Target labels are used ONLY for final evaluation; never for instruction proposal, refinement, demonstration choice or selection.

## Validation performed (`tests/test_data.py`, `data_report.json`)
Unique ids and text hashes per file; no missing text; label↔label_name consistent; exact class counts; split provenance; **zero** normalised-text overlap between
every pair of the five files (including source↔target).

## Caveats that are part of the study
- **Different annotation perspectives.** TweetEval sentiment (SemEval-2017 Task 4) labels the overall sentiment a tweet's author expresses. Financial PhraseBank annotators
  were instructed to judge only the information in the sentence *from the viewpoint of an investor*: does it plausibly raise, lower or not affect the stock price? A sentence
  can express good news for one party and be labelled negative for investors, and factual statements that are emotionally charged in tweets are often neutral here.
  Domain shift (register, vocabulary, length) and this label-semantics shift are both part of the transfer challenge; errors cannot be attributed to vocabulary alone.
- **Class distributions differ by design.** Source test is class-balanced (300/class), so its accuracy and macro-F1 are on a balanced base. Target metrics reflect the
  retained natural distribution (61% neutral), so accuracy there is dominated by neutral behaviour and is not comparable with source accuracy; macro-F1 is reported alongside.
- **Financial PhraseBank was inspected in earlier projects**, so target results here are exploratory, not fresh confirmation of a newly developed method.
  Additionally, in this project a throughput probe scored the target once with the fixed baseline instruction and zero/six non-selected demonstrations (see `docs/PROTOCOL.md`); no decision depended on it.
