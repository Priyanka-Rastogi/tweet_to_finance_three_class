# tweet_to_finance_three_class
Frozen Qwen2.5-0.5B-Instruct prompt adaptation, TweetEval-sentiment → Financial PhraseBank (3 classes). Actual path: `/workspace/priyanka/tweet_to_finance_three_class`.
Start with `docs/RESEARCH_PROGRESS_REPORT.md`; protocol `docs/PROTOCOL.md`; audit `docs/BUG_LOG.md`; data `data/DATASET_README.md`; tables `results/main/summary.md`, `results/main/lineage_analysis.md`, `results/main/verification_report.md`.

## Reproduce
```
python3 -m venv --system-site-packages .venv && . .venv/bin/activate && pip install -r requirements.txt
export HF_HOME=$PWD/cache/hf
python -I src/prep_data.py            # CSVs + data/data_report.json
python -m pytest tests                # data, scoring, protocol audit
python -I -u src/instructions.py      # stage 1 (smoke: --smoke --cache smoke --results_dir results/smoke)
python -I -u src/search.py            # stage 2, freezes results/main/frozen_prompt_manifest.json (+ .sha256)
./scripts/run_final.sh <search_pid>   # or run evaluate.py, verify_results.py, analyze.py, lineage_analysis.py in order
```
Resume: all stages are re-runnable; scores are cached content-addressed in `cache/main/scores.jsonl` (smoke uses `cache/smoke`). No weights are updated.
