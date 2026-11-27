"""Stage 4: REFUSES unless fitted calibrators match their recorded hash. Scores holdout/source_test/target for all 36 prompts, applies the frozen C0/C1/C2/gated. No refit."""
import json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(ROOT / "stage3_source_calibration_v1/src")); sys.path.insert(0, str(STAGE / "src")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import calib3 as C
import score4 as S

LAB = ["lp_negative", "lp_neutral", "lp_positive"]


def main():
    S.frozen_guard()
    cal = json.load(open(STAGE / "results/fitted_calibrators.json"))["prompts"]; prompts = S.prompts_checked(False)
    import subprocess; r = subprocess.run([sys.executable, "-B", "-I", "-u", str(STAGE / "src/score4.py"), "--splits", "holdout,source_test,target"], capture_output=True, text=True); print(r.stdout, flush=True)
    if r.returncode: raise SystemExit("scoring failed:\n" + r.stderr[-2000:])
    out = STAGE / "results/predictions"; out.mkdir(parents=True, exist_ok=True); t_apply = 0.0
    for p in prompts:
        pid, c = p["prompt_id"], cal[p["prompt_id"]]
        for d in S.EVAL:
            df = pd.read_csv(S.SPLIT[d], usecols=["id"]); lp = pd.read_csv(STAGE / f"results/scores/{pid}__{S.TAG[d]}.csv", float_precision="round_trip").set_index("id").loc[df.id][LAB].values
            t0 = time.time(); z = C.to_z(lp)
            pr = {"C0": C.predict(z), "C1": C.predict(C.apply_c1(z, c["c1"]["b"])) if c["c1"]["converged"] else np.full(len(z), -1),
                  "C2": C.predict(C.apply_c2(z, c["c2"]["a"], c["c2"]["b"])) if c["c2"]["converged"] else np.full(len(z), -1)}; t_apply += time.time() - t0
            pd.DataFrame({"id": df.id.values, **{k: lp[:, i] for i, k in enumerate(LAB)}, "pred_C0": pr["C0"], "pred_C1": pr["C1"], "pred_C2": pr["C2"], "pred_gated": pr[c["choice"]], "gated_choice": c["choice"]}).to_csv(out / f"{pid}__{d}.csv", index=False)
    cf = STAGE / "results/scoring_costs.json"; old = json.load(open(cf)); old["apply_seconds_all"] = t_apply; json.dump(old, open(cf, "w"), indent=1); print("applied files:", len(list(out.glob("*.csv"))))


if __name__ == "__main__":
    main()
