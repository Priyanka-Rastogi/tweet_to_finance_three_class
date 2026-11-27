# Stage 2 (calib-v1): diagnosis + contextual-calibration baseline
Separate versioned directory; the completed experiment (`../results/main`, `../docs`, `../src`, `../configs`, `../cache/main`, `../data`) is read-only here (hashes in `original_artifacts_sha256.txt`, re-checked by the verifier).
Read first: `docs/REPORT_STAGE2.md`; protocol `docs/PROTOCOL_STAGE2.md` (frozen, hash in `logs/config_freeze.sha256`); bugs `docs/BUG_LOG_STAGE2.md`; tables `results/summary_stage2.md`; verification `results/verification_stage2.md`.

## Commands (from the project root, venv active, `export HF_HOME=$PWD/cache/hf`)
```
python -m pytest tests stage2_calibration_v1/tests                          # 30 tests
python -I -u stage2_calibration_v1/src/run_calibration.py --smoke           # source-only smoke (results_smoke/, cache_smoke/)
python -I -u stage2_calibration_v1/src/run_calibration.py                   # full run; resumable via stage2_calibration_v1/cache/scores.jsonl
python -I stage2_calibration_v1/src/diagnose.py                             # diagnostics of ORIGINAL predictions
python -I stage2_calibration_v1/src/analyze_calibration.py                  # metrics, bootstrap, costs
python -I stage2_calibration_v1/src/verify_calibration.py                   # independent recomputation (exit 0 = all pass)
```
Config: `configs/calibration.yaml`. Outputs: `results/predictions/<cond>__<dataset>.csv` (id, pred_uncalibrated, pred_calibrated, lp_*, cal_*), `results/calibration_bias.json` (all content-free scores and q), `results/reproduction_check.json`, `results/stage2_costs.json`.
Resume after interruption: re-run the full command; completed scoring is cached.
