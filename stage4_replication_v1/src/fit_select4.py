"""Stage 4: fit C1/C2 per prompt on calib_fit, evaluate on calib_dev, compute the moderator m_p (UNCALIBRATED dev hard neutral share), apply the stage-3 gate,
write parameters + choice, record sha256. Evaluation sets are never read here."""
import argparse, hashlib, json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(ROOT / "stage3_source_calibration_v1/src")); sys.path.insert(0, str(STAGE / "src"))
import numpy as np, pandas as pd, yaml
from scipy.special import softmax
import calib3 as C
from score4 import prompts_checked

LAB = ["lp_negative", "lp_neutral", "lp_positive"]; cfg = yaml.safe_load(open(STAGE / "configs/replication.yaml"))
rs = lambda path, ids: pd.read_csv(path, float_precision="round_trip").set_index("id").loc[ids][LAB].values


def main(a):
    res = STAGE / ("results_smoke" if a.smoke else "results"); sd = res / "scores"
    if not a.smoke and (STAGE / "logs/calibrators_frozen.sha256").exists(): raise SystemExit("REFUSED: calibrators already frozen")
    fit = pd.read_csv(ROOT / cfg["data"]["fit"], usecols=["id", "label"]); dev = pd.read_csv(ROOT / cfg["data"]["dev"], usecols=["id", "label"])
    if a.smoke: fit, dev = [d.groupby("label").head(cfg["smoke"]["per_class"]).reset_index(drop=True) for d in (fit, dev)]
    out = {"version": cfg["version"], "config_sha256": hashlib.sha256((STAGE / "configs/replication.yaml").read_bytes()).hexdigest(), "smoke": a.smoke, "prompts": {}}
    for p in prompts_checked(a.smoke):
        pid = p["prompt_id"]; zf = C.to_z(rs(sd / f"{pid}__calib_fit.csv", fit.id)); zd = C.to_z(rs(sd / f"{pid}__calib_dev.csv", dev.id)); yf, yd = fit.label.values, dev.label.values
        t0 = time.time(); c1 = C.fit_prior_match(zf); t1 = time.time(); c2 = C.fit_vector_scale(zf, yf); t2 = time.time()
        preds = {"C0": C.predict(zd)}
        if c1["converged"]: preds["C1"] = C.predict(C.apply_c1(zd, c1["b"]))
        if c2["converged"]: preds["C2"] = C.predict(C.apply_c2(zd, c2["a"], c2["b"]))
        dm = {c: C.summarize(yd, pr) for c, pr in preds.items()}; choice, adopted = C.gated_choice(dm, {"C1": c1["converged"], "C2": c2["converged"]}, 0.01)
        m = float(np.mean(preds["C0"] == 1))                    # moderator: uncalibrated hard neutral share on dev (source only)
        out["prompts"][pid] = {"family": p["family"], "variant": p["variant"], "moderator_dev_neutral_share": m, "c1": c1, "c2": c2, "fit_seconds": {"C1": t1 - t0, "C2": t2 - t1},
                               "dev_metrics": {c: {k: v[k] for k in ("accuracy", "macro_f1", "recall", "predicted_share", "tv_pred_vs_gold")} for c, v in dm.items()},
                               "dev_gain_vs_C0": {c: dm[c]["macro_f1"] - dm["C0"]["macro_f1"] for c in dm if c != "C0"}, "adopted": adopted, "choice": choice}
        print(pid, f"m={m:.3f}", "C1", c1["converged"], "C2", c2["converged"], "devF1", {c: round(v["macro_f1"], 3) for c, v in dm.items()}, "->", choice, flush=True)
    path = res / "fitted_calibrators.json"; path.write_text(json.dumps(out, indent=1))
    if not a.smoke: (STAGE / "logs/calibrators_frozen.sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "  results/fitted_calibrators.json\n"); print("FROZEN calibrators")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); main(ap.parse_args())
