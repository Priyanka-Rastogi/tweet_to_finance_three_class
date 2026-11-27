# Stage 3 (srccal-v1): source-only calibration
Read `docs/REPORT_STAGE3.md`; frozen protocol `docs/PROTOCOL_STAGE3.md` + `docs/AMENDMENT_1.md` (hashes in `logs/config_freeze.sha256`); bugs `docs/BUG_LOG_STAGE3.md`; tables `results/summary_stage3.md`; confusion matrices `results/confusion_matrices_stage3.md`; verification `results/verification_stage3.md`.
Earlier stages are read-only (`original_artifacts_sha256.txt`).

## Commands (project root, venv active, `export HF_HOME=$PWD/cache/hf`; use `python -B -I -u`)
```
python -B -m pytest stage3_source_calibration_v1/tests -p no:cacheprovider      # 20 tests
python -B -I stage3_source_calibration_v1/src/build_splits.py           # data/ (aborts on any overlap)
python -B -I stage3_source_calibration_v1/src/build_prompt_manifest.py          # 11 conditions -> 8 prompts
python -B -I -u stage3_source_calibration_v1/src/score_sets.py --splits fit,dev --smoke   # source-only smoke (cache_smoke, results_smoke)
python -B -I stage3_source_calibration_v1/src/fit_select.py --smoke
python -B -I -u stage3_source_calibration_v1/src/score_sets.py --splits fit,dev          # full; resumable (cache/scores.jsonl)
python -B -I stage3_source_calibration_v1/src/fit_select.py                              # fits + gate; writes logs/calibrators_frozen.sha256; refuses a second run
python -B -I -u stage3_source_calibration_v1/src/score_holdout_apply.py                  # refuses unless the frozen hash matches
python -B -I -u stage3_source_calibration_v1/src/analyze3.py
python -B -I stage3_source_calibration_v1/src/verify3.py                                # exit 0 = all checks pass
```
Resume after interruption: re-run the failed step; scoring is cached and each guarded step checks its prerequisite hash.
