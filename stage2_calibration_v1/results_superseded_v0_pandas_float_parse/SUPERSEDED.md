# SUPERSEDED — do not use
Produced by run_calibration.py before the float-parse fix: stage-1 `lp_*` columns were read with pandas' default (non-round-trip) float parser, so saved
scores differ from stage 1 by up to ~9e-16 (1 ulp) in some rows. Predictions were unaffected in the checks run, but "saved scores identical to stage 1" did not hold,
and the independent verifier failed 22/136 checks on exactly that. Replaced by `results/` after reading with `float_precision="round_trip"`.
No calibrated metric from this directory was inspected before the fix.
