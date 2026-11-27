"""Stage 2 / calib-v1 runner. Reads the frozen stage-1 manifest and original predictions (read-only), estimates a bias vector q per UNIQUE
frozen prompt from content-free inputs, writes calibrated predictions for every condition, and audits score reuse by fully re-scoring
every unique prompt in an independent cache. Resumable (stage-2 score cache). No gold label is read here."""
import argparse, hashlib, json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, torch, yaml
from common import load_json, save_json
from scoring import Scorer
import calibration as C

LABELS = ["negative", "neutral", "positive"]


def load_orig(path, ids):
    """Stage-1 prediction CSV rows for `ids`. Round-trip float parsing: the default pandas parser can be 1 ulp off, which would silently alter 'saved' scores."""
    return pd.read_csv(path, float_precision="round_trip").set_index("id").loc[ids]


def main(a):
    cfg = yaml.safe_load(open(STAGE / "configs/calibration.yaml")); orig = ROOT / cfg["original_results_dir"]
    sub = cfg["smoke"] if a.smoke else None
    cache = STAGE / (sub["cache_subdir"] if a.smoke else cfg["cache_subdir"]); out = STAGE / (sub["results_subdir"] if a.smoke else "results")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((orig / "frozen_prompt_manifest.json").read_bytes()).hexdigest()
    assert h == cfg["manifest_sha256"] == (orig / "frozen_prompt_manifest.sha256").read_text().strip(), "frozen manifest differs from protocol"
    man = load_json(orig / "frozen_prompt_manifest.json")["conditions"]
    prompts, cond2p = {}, {}
    for cond, v in man.items():
        key = (v["instruction_text"], tuple(v["demo_ids"]))
        if key not in prompts:
            prompts[key] = {"id": f"P{len(prompts):02d}", "instruction": v["instruction_text"], "demos": [(d["text"], d["label_name"]) for d in v["demos"]],
                            "demo_ids": v["demo_ids"], "conditions": []}
        prompts[key]["conditions"].append(cond); cond2p[cond] = prompts[key]["id"]
    P = {p["id"]: p for p in prompts.values()}
    datasets = {"source_test": ROOT / "data/source_test.csv"} | ({} if a.smoke else {"target": ROOT / "data/target_financial_phrasebank.csv"})
    ids = {}
    for d, path in datasets.items():                       # ids/texts only; gold labels are not loaded into any prediction path
        df = pd.read_csv(path, usecols=["id", "text", "label"]); 
        if a.smoke: df = df.groupby("label").head(sub["n_per_class"])
        ids[d] = df[["id", "text"]].reset_index(drop=True)
    sc = Scorer(str(cache))
    # ---- 1. calibration overhead: content-free scoring only ----
    t0 = time.time(); base = dict(sc.stats); bias = {}
    for pid, p in P.items():
        cf, q, lens = C.estimate_bias(sc, p["instruction"], p["demos"], cfg["content_free_inputs"])
        bias[pid] = {"conditions": p["conditions"], "instruction_text": p["instruction"], "demo_ids": p["demo_ids"], "content_free_inputs": cfg["content_free_inputs"],
                     "content_free_log_likelihoods": cf.tolist(), "content_free_probabilities": C.softmax(cf).tolist(), "q": q.tolist(), "q_labels": LABELS,
                     "prefix_token_lengths": lens, "calibration_key": C.calibration_key(sc.meta_hash, p["instruction"], p["demos"], cfg["content_free_inputs"], cfg["epsilon"], cfg["strength"])}
        print(pid, p["conditions"], "q =", np.round(q, 4).tolist(), flush=True)
    cal_cost = {"seconds": time.time() - t0, "forward_examples": sc.stats["forward_examples"] - base["forward_examples"], "tokens": sc.stats["tokens"] - base["tokens"],
                "prompts": len(P), "content_free_inputs_per_prompt": len(cfg["content_free_inputs"])}
    save_json({"version": C.CALIB_VERSION, "epsilon": cfg["epsilon"], "strength": cfg["strength"], "prompts": bias}, out / "calibration_bias.json")
    # ---- 2. calibrated predictions for every condition (from the saved stage-1 scores) ----
    t0 = time.time(); mism = {}
    for cond in man:
        q = np.array(bias[cond2p[cond]]["q"])
        for d in datasets:
            o = load_orig(orig / f"predictions/{cond}__{d}.csv", ids[d].id)
            lp = o[["lp_negative", "lp_neutral", "lp_positive"]].values
            mism[f"{cond}__{d}"] = int((C.predict(lp) != o.pred.values).sum())     # saved pred must equal argmax of saved scores
            cal = C.calibrated_scores(lp, q, cfg["epsilon"], cfg["strength"])
            pd.DataFrame({"id": o.index, "pred_uncalibrated": o.pred.values, "pred_calibrated": C.predict(cal), "lp_negative": lp[:, 0], "lp_neutral": lp[:, 1],
                          "lp_positive": lp[:, 2], "cal_negative": cal[:, 0], "cal_neutral": cal[:, 1], "cal_positive": cal[:, 2]}).to_csv(out / f"predictions/{cond}__{d}.csv", index=False)
    assert sum(mism.values()) == 0, mism
    post_seconds = time.time() - t0
    # ---- 3. reuse audit: fully re-score each unique prompt with the verified scorer in the independent cache ----
    t0 = time.time(); base = dict(sc.stats); audit = {}
    for pid, p in P.items():
        ref_cond = p["conditions"][0]
        for d in datasets:
            r = sc.score(p["instruction"], p["demos"], list(zip(ids[d].id, ids[d].text))); new = np.array([r[i] for i in ids[d].id])
            o = load_orig(orig / f"predictions/{ref_cond}__{d}.csv", ids[d].id); old = o[["lp_negative", "lp_neutral", "lp_positive"]].values
            audit[f"{pid}__{d}"] = {"n": len(new), "max_abs_diff_logprob": float(np.abs(new - old).max()), "mean_abs_diff_logprob": float(np.abs(new - old).mean()),
                                    "uncalibrated_prediction_flips_vs_original": int((C.predict(new) != o.pred.values).sum()),
                                    "calibrated_prediction_flips_recomputed_vs_saved_lp": int((C.predict(C.calibrated_scores(new, bias[pid]["q"])) != C.predict(C.calibrated_scores(old, bias[pid]["q"]))).sum())}
        print("audit", pid, {k: (v["max_abs_diff_logprob"], v["uncalibrated_prediction_flips_vs_original"]) for k, v in audit.items() if k.startswith(pid)}, flush=True)
    save_json(audit, out / "reproduction_check.json")
    audit_cost = {"seconds": time.time() - t0, "forward_examples": sc.stats["forward_examples"] - base["forward_examples"], "tokens": sc.stats["tokens"] - base["tokens"],
                  "cache_hits": sc.stats["cache_hits"] - base["cache_hits"]}
    save_json({"calibration_overhead": cal_cost, "posthoc_adjustment_seconds": post_seconds, "reuse_audit_rescoring": audit_cost,
               "torch_peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "unique_prompts": len(P), "conditions": len(man),
               "prompt_map": {c: cond2p[c] for c in man}}, out / "stage2_costs.json")
    save_json({"unique_prompts": {pid: {"conditions": p["conditions"], "instruction_text": p["instruction"], "demo_ids": p["demo_ids"]} for pid, p in P.items()}}, out / "unique_prompts.json")
    print("done", json.dumps({"cal": cal_cost, "audit": audit_cost}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); main(ap.parse_args())
