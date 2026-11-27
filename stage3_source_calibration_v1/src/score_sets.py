"""Score the 8 distinct frozen prompts on a source split with the stage-1 verified scorer (read-only import), independent stage-3 cache.
Items carry no labels. The holdout can only be scored after the calibrators were fitted/selected and their hash recorded."""
import argparse, hashlib, json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd, torch, yaml

SPLIT_FILE = {"fit": "calib_fit", "dev": "calib_dev", "holdout": "source_holdout_v2"}


def load_prompts():
    return json.load(open(STAGE / "results/prompts_full.json"))


def subset(df, smoke, n=30):
    return df.groupby("label").head(n).reset_index(drop=True) if smoke else df


def frozen_guard():
    h, f = STAGE / "logs/calibrators_frozen.sha256", STAGE / "results/fitted_calibrators.json"
    if not (h.exists() and f.exists()): raise SystemExit("REFUSED: calibrators are not fitted/frozen yet (no logs/calibrators_frozen.sha256)")
    if hashlib.sha256(f.read_bytes()).hexdigest() != h.read_text().split()[0]: raise SystemExit("REFUSED: fitted_calibrators.json differs from its recorded hash")


def score_split(sc, prompts, df, outdir, tag):
    outdir.mkdir(parents=True, exist_ok=True); t0 = time.time(); base = dict(sc.stats)
    for p in prompts:
        r = sc.score(p["instruction_text"], [tuple(d) for d in p["demos"]], list(zip(df.id, df.text)))
        pd.DataFrame({"id": df.id, "lp_negative": [r[i][0] for i in df.id], "lp_neutral": [r[i][1] for i in df.id], "lp_positive": [r[i][2] for i in df.id]}).to_csv(outdir / f"{p['prompt_id']}__{tag}.csv", index=False)
    return {"seconds": time.time() - t0, "forward_examples": sc.stats["forward_examples"] - base["forward_examples"], "tokens": sc.stats["tokens"] - base["tokens"],
            "cache_hits": sc.stats["cache_hits"] - base["cache_hits"], "n_examples": len(df), "n_prompts": len(prompts)}


def main(a):
    from scoring import Scorer
    splits = a.splits.split(","); assert set(splits) <= set(SPLIT_FILE)
    if "holdout" in splits:
        assert not a.smoke, "smoke is source fit/dev only"; frozen_guard()
    cache = STAGE / ("cache_smoke" if a.smoke else "cache"); out = STAGE / ("results_smoke" if a.smoke else "results") / "scores"
    sc = Scorer(str(cache)); prompts = load_prompts(); costs = {}
    for s in splits:
        df = subset(pd.read_csv(STAGE / f"data/{SPLIT_FILE[s]}.csv", usecols=["id", "text", "label"]), a.smoke)
        costs[s] = score_split(sc, prompts, df[["id", "text"]], out, SPLIT_FILE[s]); print(s, json.dumps(costs[s]), flush=True)
    cf = out.parent / "scoring_costs.json"; old = json.load(open(cf)) if cf.exists() else {}
    json.dump({**old, **costs, "torch_peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}, open(cf, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", required=True); ap.add_argument("--smoke", action="store_true"); main(ap.parse_args())
