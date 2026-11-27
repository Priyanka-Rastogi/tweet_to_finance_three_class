# Stage 4 (repl-v1): replication of source-only calibration across independent prompt families
Read `docs/REPORT_REPLICATION.md`; frozen protocol `docs/PROTOCOL_REPLICATION.md` + `docs/AMENDMENT_1_REPL.md` (hashes in `logs/config_freeze.sha256`); bugs `docs/BUG_LOG_REPLICATION.md`; tables `results/summary_stage4.md`; matrices `results/confusion_matrices_stage4.md`; verification `results/verification_stage4.md`. Earlier stages are read-only (`original_artifacts_sha256.txt`).
## Commands (project root, venv active, `export HF_HOME=$PWD/cache/hf`)
```
python -B -I stage4_replication_v1/src/make_families.py                      # 12 families / 36 prompts, source-only; writes logs/prompts_frozen.sha256 (refuses re-run)
python -B -m pytest stage4_replication_v1/tests -p no:cacheprovider          # 13 tests
python -B -I -u stage4_replication_v1/src/score4.py --splits fit,dev --smoke   # source-only smoke (2 families)
python -B -I stage4_replication_v1/src/fit_select4.py --smoke
python -B -I -u stage4_replication_v1/src/score4.py --splits fit,dev          # full, resumable (cache/scores.jsonl)
python -B -I stage4_replication_v1/src/fit_select4.py                         # fits + gate; freezes calibrators; refuses a second run
python -B -I -u stage4_replication_v1/src/apply4.py                           # refuses unless the frozen hash matches; scores holdout/source_test/target
python -B -I -u stage4_replication_v1/src/analyze4.py                         # ~6 min (cluster bootstrap)
python -B -I stage4_replication_v1/src/verify4.py                             # exit 0 = all checks pass
```
