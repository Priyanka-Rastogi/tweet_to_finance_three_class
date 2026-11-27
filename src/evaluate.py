"""Stage 3: evaluate the FROZEN prompts on source test (balanced) and target Financial PhraseBank. Writes per-run prediction CSVs
(id, pred, summed log-probs) -- gold labels are joined later by id from the data CSVs."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, LABELS, load_yaml, save_json, load_json
from scoring import Scorer, macro_metrics


def main(a):
    cfg = load_yaml(a.config); res = ROOT / (a.results_dir or cfg["results_dir"])
    h = hashlib.sha256((res / "frozen_prompt_manifest.json").read_bytes()).hexdigest()
    assert h == (res / "frozen_prompt_manifest.sha256").read_text().strip(), "manifest changed after freezing"
    man = load_json(res / "frozen_prompt_manifest.json"); sc = Scorer(a.cache or cfg["cache"])
    data = {"source_test": pd.read_csv(ROOT / "data/source_test.csv"), "target": pd.read_csv(ROOT / "data/target_financial_phrasebank.csv")}
    if a.smoke: data = {k: v.groupby("label").head(10) for k, v in data.items()}
    (res / "predictions").mkdir(exist_ok=True); (res / "metrics").mkdir(exist_ok=True); costs = {}
    for cond, spec in man["conditions"].items():
        demos = [(d["text"], d["label_name"]) for d in spec["demos"]]
        for dname, df in data.items():
            sc.stats.update({k: 0 if not isinstance(v, float) else 0.0 for k, v in sc.stats.items()}); t0 = time.time()
            r = sc.score(spec["instruction_text"], demos, list(zip(df.id, df.text)))       # items carry NO labels
            lp = np.array([r[i] for i in df.id]); pred = [sc.predict(x) for x in lp]
            pd.DataFrame({"id": df.id, "pred": pred, "lp_negative": lp[:, 0], "lp_neutral": lp[:, 1], "lp_positive": lp[:, 2]}).to_csv(
                res / f"predictions/{cond}__{dname}.csv", index=False)
            m = macro_metrics(df.label.values, pred); save_json(m, res / f"metrics/{cond}__{dname}.json")
            costs[f"{cond}__{dname}"] = dict(sc.stats) | {"wall_seconds": time.time() - t0, "n": len(df)}
            print(cond, dname, f'acc {m["accuracy"]:.3f} f1 {m["macro_f1"]:.3f}', flush=True)
    costs["torch_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    costs["model"] = {"trainable_params": sc.trainable_params, "total_params": sc.total_params, "answer_token_lengths": dict(zip(LABELS, sc.answer_lens))}
    save_json(costs, res / "final_eval_costs.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/experiment.yaml"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache"); ap.add_argument("--results_dir"); main(ap.parse_args())
