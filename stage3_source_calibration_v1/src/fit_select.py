"""Stage 3 step 6: fit C1/C2 per prompt on calib_fit scores (labels only for C2, from calib_fit), evaluate on calib_dev, apply the frozen source gate,
write parameters + convergence + choice, and record their sha256. Evaluation sets (holdout/source_test/target) are never read here."""
import argparse, hashlib, json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STAGE / "src"))
import numpy as np, pandas as pd, yaml
from scipy.special import softmax
import calib3 as C
from score_sets import subset, load_prompts

LAB = ["lp_negative", "lp_neutral", "lp_positive"]
cfg = yaml.safe_load(open(STAGE / "configs/calibration_stage3.yaml"))


def read_scores(path, ids):
    return pd.read_csv(path, float_precision="round_trip").set_index("id").loc[ids][LAB].values


def main(a):
    res_dir = STAGE / ("results_smoke" if a.smoke else "results"); sd = res_dir / "scores"
    if not a.smoke and (STAGE / "logs/calibrators_frozen.sha256").exists(): raise SystemExit("REFUSED: calibrators already frozen; no refit allowed")
    fit = subset(pd.read_csv(STAGE / "data/calib_fit.csv", usecols=["id", "label"]), a.smoke); dev = subset(pd.read_csv(STAGE / "data/calib_dev.csv", usecols=["id", "label"]), a.smoke)
    out = {"version": cfg["version"], "config_sha256": hashlib.sha256((STAGE / "configs/calibration_stage3.yaml").read_bytes()).hexdigest(), "smoke": a.smoke, "n_fit": len(fit), "n_dev": len(dev), "prompts": {}}
    for p in load_prompts():
        pid = p["prompt_id"]; zf = C.to_z(read_scores(sd / f"{pid}__calib_fit.csv", fit.id)); zd = C.to_z(read_scores(sd / f"{pid}__calib_dev.csv", dev.id)); yf, yd = fit.label.values, dev.label.values
        t0 = time.time(); c1 = C.fit_prior_match(zf); t1 = time.time(); c2 = C.fit_vector_scale(zf, yf); t2 = time.time()
        preds = {"C0": C.predict(zd)}; fitp = {"C0": zf}
        if c1["converged"]: preds["C1"] = C.predict(C.apply_c1(zd, c1["b"])); fitp["C1"] = C.apply_c1(zf, c1["b"])
        if c2["converged"]: preds["C2"] = C.predict(C.apply_c2(zd, c2["a"], c2["b"])); fitp["C2"] = C.apply_c2(zf, c2["a"], c2["b"])
        dev_m = {c: C.summarize(yd, pr) for c, pr in preds.items()}
        choice, adopted = C.gated_choice(dev_m, {"C1": c1["converged"], "C2": c2["converged"]}, cfg["source_gate"]["delta_adopt"])
        out["prompts"][pid] = {"conditions": p["conditions"], "c1": c1, "c2": c2, "fit_seconds": {"C1": t1 - t0, "C2": t2 - t1},
                               "fit_soft_marginal": {c: softmax(z, axis=1).mean(0).tolist() for c, z in fitp.items()},
                               "fit_hard_share": {c: (np.bincount(C.predict(z), minlength=3) / len(z)).tolist() for c, z in fitp.items()},
                               "dev_metrics": {c: {k: m[k] for k in ("accuracy", "macro_f1", "recall", "predicted_share", "tv_pred_vs_gold")} for c, m in dev_m.items()},
                               "dev_gain_vs_C0": {c: dev_m[c]["macro_f1"] - dev_m["C0"]["macro_f1"] for c in dev_m if c != "C0"}, "adopted": adopted, "choice": choice}
        print(pid, "C1 conv", c1["converged"], "C2 conv", c2["converged"], "dev F1", {c: round(m["macro_f1"], 3) for c, m in dev_m.items()}, "-> choice", choice, flush=True)
    path = res_dir / "fitted_calibrators.json"; path.write_text(json.dumps(out, indent=1))
    if not a.smoke:
        (STAGE / "logs/calibrators_frozen.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "  results/fitted_calibrators.json\n"); print("FROZEN calibrators")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); main(ap.parse_args())
