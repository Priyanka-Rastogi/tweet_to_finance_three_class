"""Stage 4: score the 36 frozen prompts with the stage-1 verified scorer (read-only import), independent stage-4 cache.
fit/dev may be scored any time; holdout/source_test/target ONLY after the calibrators are fitted and their hash recorded."""
import argparse, hashlib, json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "stage3_source_calibration_v1/src"))
import pandas as pd, torch, yaml

cfg = yaml.safe_load(open(STAGE / "configs/replication.yaml")); D = cfg["data"]
SPLIT = {"fit": ROOT / D["fit"], "dev": ROOT / D["dev"], "holdout": ROOT / D["holdout"], "source_test": ROOT / D["source_test"], "target": ROOT / D["target"]}
TAG = {"fit": "calib_fit", "dev": "calib_dev", "holdout": "source_holdout_v2", "source_test": "source_test", "target": "target"}
EVAL = ("holdout", "source_test", "target")


def prompts_checked(smoke=False):
    f = STAGE / "results/prompts_full.json"; rec = (STAGE / "logs/prompts_frozen.sha256").read_text().split()[0]
    assert hashlib.sha256(f.read_bytes()).hexdigest() == rec, "prompt manifest differs from its frozen hash"
    P = json.load(open(f)); return [p for p in P if p["family"] in ("F00", "F01")] if smoke else P


def frozen_guard(base=STAGE):
    h, f = base / "logs/calibrators_frozen.sha256", base / "results/fitted_calibrators.json"
    if not (h.exists() and f.exists()): raise SystemExit("REFUSED: calibrators are not fitted/frozen yet")
    if hashlib.sha256(f.read_bytes()).hexdigest() != h.read_text().split()[0]: raise SystemExit("REFUSED: fitted_calibrators.json differs from its recorded hash")


def main(a):
    from scoring import Scorer
    import score_sets as S3                                # stage-3 helper score_split (path-agnostic), read-only
    splits = a.splits.split(",")
    if any(s in EVAL for s in splits):
        assert not a.smoke, "smoke never scores evaluation sets"; frozen_guard()
    sc = Scorer(str(STAGE / ("cache_smoke" if a.smoke else "cache"))); prompts = prompts_checked(a.smoke); out = STAGE / ("results_smoke" if a.smoke else "results") / "scores"; costs = {}
    for s in splits:
        df = pd.read_csv(SPLIT[s], usecols=["id", "text", "label"])
        if a.smoke: df = df.groupby("label").head(cfg["smoke"]["per_class"]).reset_index(drop=True)
        costs[s] = S3.score_split(sc, prompts, df[["id", "text"]], out, TAG[s]); print(s, json.dumps(costs[s]), flush=True)
    cf = out.parent / "scoring_costs.json"; old = json.load(open(cf)) if cf.exists() else {}
    json.dump({**old, **costs, "torch_peak_mem_gb": max(torch.cuda.max_memory_allocated() / 1e9, old.get("torch_peak_mem_gb", 0))}, open(cf, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", required=True); ap.add_argument("--smoke", action="store_true"); main(ap.parse_args())
