"""Aggregate saved metrics/predictions into summary tables + paired test-example bootstrap (conditional on the saved searches)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, LABELS, load_yaml, load_json, save_json

SEEDS = [0, 1, 2]
RUNS = {"A": ["A"], "B": ["B"], "C": [f"C_seed{s}" for s in SEEDS], "D": [f"D_seed{s}" for s in SEEDS], "E": [f"E_seed{s}" for s in SEEDS]}
COMP = [("B", "A"), ("C", "A"), ("D", "B"), ("E", "B"), ("E", "D"), ("D", "A"), ("E", "A"), ("E", "C")]


def boot_metric(W, y, preds):
    """W: R x n resample counts. preds: list of pred arrays (one per seed). returns (acc[R], f1[R]) averaged over the runs."""
    n = W.sum(1); acc = np.zeros(len(W)); f1 = np.zeros(len(W))
    for p in preds:
        cm = np.stack([[W @ ((y == g) & (p == c)) for c in range(3)] for g in range(3)])   # 3x3xR
        tp = np.einsum("iir->ir", cm); pp = cm.sum(0); rr = cm.sum(1)
        pr = np.divide(tp, pp, out=np.zeros_like(tp, dtype=float), where=pp > 0); rc = np.divide(tp, rr, out=np.zeros_like(tp, dtype=float), where=rr > 0)
        f = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0)
        acc += tp.sum(0) / n; f1 += f.mean(0)
    return acc / len(preds), f1 / len(preds)


def main(res_dir, smoke=False):
    cfg = load_yaml("configs/experiment.yaml"); res = ROOT / res_dir; man = load_json(res / "frozen_prompt_manifest.json")
    data = {"source_test": pd.read_csv(ROOT / "data/source_test.csv"), "target": pd.read_csv(ROOT / "data/target_financial_phrasebank.csv")}
    if smoke: data = {k: v.groupby("label").head(10) for k, v in data.items()}
    out = {"metrics": {}, "bootstrap": {}}; md = ["# Results summary (auto-generated from saved files)\n"]
    for d in data:
        md.append(f"\n## {d}  (n={len(data[d])}; " + ("class-balanced 300/300/300" if d == "source_test" else "natural class distribution") + ")\n")
        md.append("| Cond | Seeds (acc / macro-F1) | Mean acc ± sd | Mean macro-F1 ± sd |\n|---|---|---|---|")
        for c, runs in RUNS.items():
            ms = [load_json(res / f"metrics/{r}__{d}.json") for r in runs]; acc = np.array([m["accuracy"] for m in ms]); f1 = np.array([m["macro_f1"] for m in ms])
            sd = lambda x: f"{x.std(ddof=1):.4f}" if len(x) > 1 else "n/a (deterministic, single run)"
            md.append(f"| {c} | " + "; ".join(f"{a:.3f}/{f:.3f}" for a, f in zip(acc, f1)) + f" | {acc.mean():.4f} ± {sd(acc)} | {f1.mean():.4f} ± {sd(f1)} |")
            out["metrics"][f"{c}__{d}"] = {"acc": acc.tolist(), "f1": f1.tolist(), "acc_mean": acc.mean(), "f1_mean": f1.mean(),
                                           "acc_sd": float(acc.std(ddof=1)) if len(acc) > 1 else None, "f1_sd": float(f1.std(ddof=1)) if len(f1) > 1 else None}
        md.append("\n**Per-class P / R / F1 / support and confusion matrices** (rows = gold, cols = predicted; order negative, neutral, positive)\n")
        for c, runs in RUNS.items():
            for r in runs:
                m = load_json(res / f"metrics/{r}__{d}.json")
                md.append(f"\n`{r}` — per class (neg/neu/pos): P={np.round(m['precision'], 3).tolist()} R={np.round(m['recall'], 3).tolist()} F1={np.round(m['f1'], 3).tolist()} support={m['support']}\n")
                md.append("| gold \\ pred | negative | neutral | positive |\n|---|---|---|---|")
                for i, row in enumerate(m["confusion"]): md.append(f"| **{LABELS[i]}** | " + " | ".join(map(str, row)) + " |")
        # bootstrap
        df = data[d]; y = df.label.values; rng = np.random.default_rng(cfg["bootstrap"]["seed"]); R = cfg["bootstrap"]["n"]
        W = rng.multinomial(len(df), np.full(len(df), 1 / len(df)), size=R).astype(float)
        P = {c: [pd.read_csv(res / f"predictions/{r}__{d}.csv").set_index("id").loc[df.id, "pred"].values for r in runs] for c, runs in RUNS.items()}
        B = {c: boot_metric(W, y, P[c]) for c in RUNS}
        md.append(f"\n**Paired test-example bootstrap ({R} resamples; same resampled examples for both conditions; seed-averaged metric)** — conditional on the saved searches/prompts; "
                  "does NOT include uncertainty from instruction proposal, demonstration sampling or search.\n\n| Comparison | Δ acc (95% CI) | Δ macro-F1 (95% CI) |\n|---|---|---|")
        for a, b in COMP:
            da, df1 = B[a][0] - B[b][0], B[a][1] - B[b][1]; ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x, 2.5):+.4f}, {np.percentile(x, 97.5):+.4f}]"
            md.append(f"| {a} − {b} | {ci(da)} | {ci(df1)} |")
            out["bootstrap"][f"{a}-{b}__{d}"] = {"acc": [da.mean(), *np.percentile(da, [2.5, 97.5])], "f1": [df1.mean(), *np.percentile(df1, [2.5, 97.5])]}
    # selections
    md.append("\n## Selected prompts\n\n| Run | Instruction | #demos | selection macro-F1 | equals B? |\n|---|---|---|---|---|")
    for k, v in man["conditions"].items():
        md.append(f"| {k} | {v['instruction_id']} | {v['size']} | {v.get('selection_macro_f1', float('nan')):.3f} | {'yes' if v['instruction_id'] == man['B_id'] and v['size'] == 0 else 'no'} |")
    # costs
    sc = load_json(res / "search/search_costs.json"); fc = load_json(res / "final_eval_costs.json"); ic = load_json(res / "instructions/instruction_costs.json")
    md.append("\n## Compute (search; 'nominal' counts every prompt×example scored as if uncached; 'actual' = new forward passes after cache reuse)\n\n| Run | configs | nominal examples | nominal tokens | actual forward examples | wall s |\n|---|---|---|---|---|---|")
    for k, v in sc["seeds"].items():
        if "preprocess_seconds" in v: continue
        md.append(f"| {k} | 60 | {v['nominal_examples']} | {v['nominal_tokens']} | {v['forward_examples']} | {v['wall_seconds']:.1f} |")
    md.append("\nDiversity preprocessing (TF-IDF+SVD+KMeans+selection), reported separately: " + "; ".join(f"{k}: {v['total_seconds_incl_selection']:.1f}s" for k, v in sc["seeds"].items() if "preprocess_seconds" in v))
    md.append(f"\nInstruction generation (separate): {ic['total_generation']}\n\nFinal-evaluation compute: " + json.dumps({k: {x: round(y, 2) if isinstance(y, float) else y for x, y in v.items()} for k, v in fc.items() if "__" in k and k.endswith("target") and (k.startswith("A") or k.startswith("D_seed0"))}) +
              f"\n\nPeak GPU memory (search/final): {sc['torch_peak_mem_gb']:.2f} / {fc['torch_peak_mem_gb']:.2f} GB. Trainable parameters: {fc['model']['trainable_params']} of {fc['model']['total_params']}. Answer token lengths: {fc['model']['answer_token_lengths']}")
    save_json(out, res / "summary.json"); (res / "summary.md").write_text("\n".join(md) + "\n"); print("\n".join(md[:60]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results_dir", default="results/main"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); main(a.results_dir, a.smoke)
