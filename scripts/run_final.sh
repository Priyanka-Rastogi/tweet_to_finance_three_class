#!/usr/bin/env bash
# Waits for the search PID (not pgrep -f, which self-matches), then final evaluation -> verification -> analysis.
set -u
cd "$(dirname "$0")/.."; . .venv/bin/activate; export HF_HOME=$PWD/cache/hf
SPID=${1:?search pid}
while kill -0 "$SPID" 2>/dev/null; do sleep 10; done
test -f results/main/frozen_prompt_manifest.sha256 || { echo "SEARCH DID NOT FREEZE MANIFEST"; exit 1; }
cp results/main/frozen_prompt_manifest.sha256 logs/frozen_manifest_at_eval_start.sha256
python -I -u src/evaluate.py > logs/evaluate.log 2>&1 || { echo "EVALUATE FAILED"; tail -20 logs/evaluate.log; exit 1; }
python -I src/verify_results.py > logs/verify.log 2>&1; python -I src/analyze.py > logs/analyze.log 2>&1
echo "DONE"; cat logs/verify.log
