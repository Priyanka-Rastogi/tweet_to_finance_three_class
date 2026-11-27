# Stage 3 source splits (srccal-v1)
Built by `src/build_splits.py` (config `configs/calibration_stage3.yaml`, frozen before building). Source: official `cardiffnlp/tweet_eval` sentiment **train** split, revision `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`,
after the stage-1 de-duplication (texts in >1 official split, conflicting labels, within-split duplicates removed). Labels: 0 negative, 1 neutral, 2 positive (verified from the dataset card in stage 1; re-asserted here).
Sampling: without replacement, `numpy.random.SeedSequence([42, 3])`, sequentially `calib_fit` → `calib_dev` → `source_holdout_v2`, class-balanced. Examples whose id **or normalised text hash** appears in `source_pool`, `source_refine`, `source_select`, `source_test` or the Financial PhraseBank target were excluded before sampling.
Available train examples per class after exclusions: {'neutral': 20353, 'positive': 17538, 'negative': 6791}.
| file | n | per class | role |
|---|---|---|---|
| calib_fit.csv | 1500 | 500 | fits C1/C2 only |
| calib_dev.csv | 900 | 300 | source gate / selection only |
| source_holdout_v2.csv | 900 | 300 | source-generalization check; never used to fit, select, revise or refit |
Validation (asserted; any failure aborts): schema, unique ids/hashes, label↔name, exact counts, **zero overlap by id and normalised-text hash against all five prior subsets and between the three new files** (18 pairs checked). Licence/citation: as `data/DATASET_README.md` (TweetEval; SemEval-2017 Task 4, CC BY 3.0 per the dataset card).
