"""Stage 3 step 7. REFUSES unless the fitted calibrators match their recorded hash. Scores source_holdout_v2 (8 prompts), then applies the frozen C0/C1/C2 and the
gated choice to the holdout, to stage-1 saved source_test scores and to saved target scores (round-trip float parsing). No refit, no selection happens here."""
import json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, torch
import calib3 as C
import score_sets as S

LAB = ["lp_negative", "lp_neutral", "lp_positive"]


def main():
    S.frozen_guard()
    from scoring import Scorer
    cal = json.load(open(STAGE / "results/fitted_calibrators.json"))["prompts"]; prompts = S.load_prompts(); sc = Scorer(str(STAGE / "cache"))
    hold = pd.read_csv(STAGE / "data/source_holdout_v2.csv", usecols=["id", "text"])
    cost = S.score_split(sc, prompts, hold, STAGE / "results/scores", "source_holdout_v2"); print("holdout scoring", json.dumps(cost), flush=True)
    ids = {"source_holdout_v2": hold.id, "source_test": pd.read_csv(ROOT / "data/source_test.csv", usecols=["id"]).id, "target": pd.read_csv(ROOT / "data/target_financial_phrasebank.csv", usecols=["id"]).id}
    out = STAGE / "results/predictions"; out.mkdir(parents=True, exist_ok=True); t_apply = 0.0
    for p in prompts:
        pid, c = p["prompt_id"], cal[p["prompt_id"]]
        for ds, idl in ids.items():
            path = (STAGE / f"results/scores/{pid}__source_holdout_v2.csv") if ds == "source_holdout_v2" else ROOT / f"results/main/predictions/{p['conditions'][0]}__{ds}.csv"
            lp = pd.read_csv(path, float_precision="round_trip").set_index("id").loc[idl][LAB].values; t0 = time.time(); z = C.to_z(lp)
            pr = {"C0": C.predict(z), "C1": C.predict(C.apply_c1(z, c["c1"]["b"])) if c["c1"]["converged"] else np.full(len(z), -1),
                  "C2": C.predict(C.apply_c2(z, c["c2"]["a"], c["c2"]["b"])) if c["c2"]["converged"] else np.full(len(z), -1)}
            t_apply += time.time() - t0
            pd.DataFrame({"id": idl.values, **{k: lp[:, i] for i, k in enumerate(LAB)}, "pred_C0": pr["C0"], "pred_C1": pr["C1"], "pred_C2": pr["C2"],
                          "pred_gated": pr[c["choice"]], "gated_choice": c["choice"]}).to_csv(out / f"{pid}__{ds}.csv", index=False)
    cf = STAGE / "results/scoring_costs.json"; old = json.load(open(cf)); old.update({"source_holdout_v2": cost, "apply_seconds_all_prompts_all_datasets": t_apply, "torch_peak_mem_gb_holdout_run": torch.cuda.max_memory_allocated() / 1e9})
    json.dump(old, open(cf, "w"), indent=1); print("applied; files:", len(list(out.glob("*.csv"))))


if __name__ == "__main__":
    main()
