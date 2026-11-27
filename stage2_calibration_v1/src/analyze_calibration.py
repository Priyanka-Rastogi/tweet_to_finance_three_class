"""Metrics, per-class effects, paired bootstrap (calibrated - uncalibrated) and cost tables for stage 2. Gold labels are joined by stable id here only."""
import json, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src"))
import numpy as np, pandas as pd, yaml
from metrics import summarize, LABELS
cfg = yaml.safe_load(open(STAGE / "configs/calibration.yaml")); out = STAGE / "results"; L = lambda p: json.load(open(p))
man = L(ROOT / "results/main/frozen_prompt_manifest.json")["conditions"]; bias = L(out / "calibration_bias.json")["prompts"]
cond2p = {c: pid for pid, b in bias.items() for c in b["conditions"]}
DATA = {"source_test": pd.read_csv(ROOT / "data/source_test.csv"), "target": pd.read_csv(ROOT / "data/target_financial_phrasebank.csv")}
GROUPS = {"A": ["A"], "B": ["B"], "C": [f"C_seed{s}" for s in range(3)], "D": [f"D_seed{s}" for s in range(3)], "E": [f"E_seed{s}" for s in range(3)]}
P = {(c, d): pd.read_csv(out / f"predictions/{c}__{d}.csv").set_index("id").loc[DATA[d].id] for c in man for d in DATA}
S = {f"{c}__{d}": {m: summarize(DATA[d].label.values, P[(c, d)][f"pred_{m}"].values) for m in ("uncalibrated", "calibrated")} for c in man for d in DATA}


def boot(W, y, p):
    cm = np.stack([[W @ ((y == g) & (p == c)) for c in range(3)] for g in range(3)]); tp = np.einsum("iir->ir", cm); pp, rr = cm.sum(0), cm.sum(1)
    pr = np.divide(tp, pp, out=np.zeros_like(tp, dtype=float), where=pp > 0); rc = np.divide(tp, rr, out=np.zeros_like(tp, dtype=float), where=rr > 0)
    f = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0)
    return {"acc": tp.sum(0) / W.sum(1), "macro_f1": f.mean(0), **{f"f1_{LABELS[k]}": f[k] for k in range(3)}, **{f"recall_{LABELS[k]}": rc[k] for k in range(3)}}


ci = lambda x: f"{x.mean():+.3f} [{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
res = {"per_condition": S, "bootstrap_unique_prompts": {}, "bootstrap_condition_seed_avg": {}}
md = ["# Stage 2 (calib-v1) results — uncalibrated vs contextually calibrated, frozen A–E prompts\n",
      "Calibrated = `score − log max(q, 1e-8)`, q from content-free inputs `N/A`, `[MASK]`, `\"\"` (Zhao et al. 2021 adaptation; strength 1.0; nothing tuned). Source test: 900, class-balanced. Target: 2259, natural distribution (61.4% neutral). "
      "Target results are exploratory (Financial PhraseBank already inspected). Seeds that selected identical prompts are the *same prediction evidence*, so the unique-prompt table is primary.\n"]
# unique prompts
uq = {}
for pid, b in bias.items():
    uq[pid] = b["conditions"]
md.append("## Prompt-specific content-free bias q (negative / neutral / positive)\n\n| prompt | conditions | q | content-free prefix tokens |\n|---|---|---|---|")
for pid, b in bias.items(): md.append(f"| {pid} | {', '.join(b['conditions'])} | {np.round(b['q'], 3).tolist()} | {b['prefix_token_lengths']} |")
for d in DATA:
    md.append(f"\n## {d} — unique prompts\n\n| prompt (conditions) | acc unc → cal | macro-F1 unc → cal | recall neg/neu/pos unc | recall neg/neu/pos cal | predicted share neg/neu/pos unc | predicted share cal | TV(pred,gold) unc → cal |\n|---|---|---|---|---|---|---|---|")
    for pid, conds in uq.items():
        u, c = S[f"{conds[0]}__{d}"]["uncalibrated"], S[f"{conds[0]}__{d}"]["calibrated"]; r = lambda l: [round(x, 3) for x in l]
        md.append(f"| {pid} ({', '.join(conds)}) | {u['accuracy']:.3f} → {c['accuracy']:.3f} | {u['macro_f1']:.3f} → {c['macro_f1']:.3f} | {r(u['recall'])} | {r(c['recall'])} | {r(u['predicted_share'])} | {r(c['predicted_share'])} | {u['tv_pred_vs_gold']:.3f} → {c['tv_pred_vs_gold']:.3f} |")
    # bootstrap per unique prompt
    df = DATA[d]; y = df.label.values; rng = np.random.default_rng(cfg["bootstrap"]["seed"]); W = rng.multinomial(len(df), np.full(len(df), 1 / len(df)), size=cfg["bootstrap"]["n"]).astype(float)
    md.append(f"\n**Paired bootstrap, calibrated − uncalibrated, per unique prompt ({cfg['bootstrap']['n']} resamples of test examples; conditional on the saved prompts — no search/proposal/demo-sampling uncertainty).**\n\n| prompt | Δacc | Δmacro-F1 | ΔF1 neg | ΔF1 neu | ΔF1 pos | Δrecall neg | Δrecall neu | Δrecall pos |\n|---|---|---|---|---|---|---|---|---|")
    for pid, conds in uq.items():
        bu, bc = boot(W, y, P[(conds[0], d)].pred_uncalibrated.values), boot(W, y, P[(conds[0], d)].pred_calibrated.values); dl = {k: bc[k] - bu[k] for k in bu}
        res["bootstrap_unique_prompts"][f"{pid}__{d}"] = {k: [float(v.mean()), *np.percentile(v, [2.5, 97.5]).tolist()] for k, v in dl.items()}
        md.append(f"| {pid} | " + " | ".join(ci(dl[k]) for k in ["acc", "macro_f1", "f1_negative", "f1_neutral", "f1_positive", "recall_negative", "recall_neutral", "recall_positive"]) + " |")
    # condition-level
    md.append(f"\n## {d} — per condition and seed (as requested; duplicates flagged)\n\n| Cond | seeds acc unc / cal | seeds macro-F1 unc / cal | mean±sd acc unc | mean±sd acc cal | mean±sd F1 unc | mean±sd F1 cal | note |\n|---|---|---|---|---|---|---|---|")
    for g, cs in GROUPS.items():
        a = {m: np.array([S[f"{c}__{d}"][m]["accuracy"] for c in cs]) for m in ("uncalibrated", "calibrated")}; f = {m: np.array([S[f"{c}__{d}"][m]["macro_f1"] for c in cs]) for m in a}
        sd = lambda x: f"{x.mean():.4f} ± {x.std(ddof=1):.4f}" if len(x) > 1 else f"{x[0]:.4f} (single run)"
        dup = len({cond2p[c] for c in cs}) < len(cs); note = f"{len({cond2p[c] for c in cs})} unique prompt(s) over {len(cs)} seeds" if len(cs) > 1 else "deterministic"
        md.append(f"| {g} | " + " ; ".join(f"{x:.3f}/{z:.3f}" for x, z in zip(a['uncalibrated'], a['calibrated'])) + " | " + " ; ".join(f"{x:.3f}/{z:.3f}" for x, z in zip(f['uncalibrated'], f['calibrated'])) +
                  f" | {sd(a['uncalibrated'])} | {sd(a['calibrated'])} | {sd(f['uncalibrated'])} | {sd(f['calibrated'])} | {note}{' — duplicates, not independent' if dup else ''} |")
        bu = [boot(W, y, P[(c, d)].pred_uncalibrated.values) for c in cs]; bc = [boot(W, y, P[(c, d)].pred_calibrated.values) for c in cs]
        da = np.mean([x["acc"] for x in bc], 0) - np.mean([x["acc"] for x in bu], 0); df1 = np.mean([x["macro_f1"] for x in bc], 0) - np.mean([x["macro_f1"] for x in bu], 0)
        res["bootstrap_condition_seed_avg"][f"{g}__{d}"] = {"acc": [float(da.mean()), *np.percentile(da, [2.5, 97.5]).tolist()], "macro_f1": [float(df1.mean()), *np.percentile(df1, [2.5, 97.5]).tolist()]}
    md.append("\nSeed-averaged calibrated − uncalibrated bootstrap per condition (conditional on saved prompts; duplicate-prompt seeds are not independent):\n\n| Cond | Δacc [95% CI] | Δmacro-F1 [95% CI] |\n|---|---|---|")
    for g in GROUPS:
        v = res["bootstrap_condition_seed_avg"][f"{g}__{d}"]; md.append(f"| {g} | {v['acc'][0]:+.3f} [{v['acc'][1]:+.3f}, {v['acc'][2]:+.3f}] | {v['macro_f1'][0]:+.3f} [{v['macro_f1'][1]:+.3f}, {v['macro_f1'][2]:+.3f}] |")
    md.append(f"\n**Labelled confusion matrices ({d}; rows gold, cols predicted; order negative, neutral, positive)**\n")
    for pid, conds in uq.items():
        for m in ("uncalibrated", "calibrated"):
            cm = S[f"{conds[0]}__{d}"][m]["confusion"]; pr = S[f"{conds[0]}__{d}"][m]
            md.append(f"`{pid} ({conds[0]}…) {m}` P={np.round(pr['precision'], 3).tolist()} R={np.round(pr['recall'], 3).tolist()} F1={np.round(pr['f1'], 3).tolist()} support={pr['support']}\n\n| gold \\ pred | negative | neutral | positive |\n|---|---|---|---|")
            md += [f"| **{LABELS[i]}** | " + " | ".join(map(str, r)) + " |" for i, r in enumerate(cm)]; md.append("")
# majority reference + costs
mr = L(out / "diagnostics/majority_reference.json"); costs = L(out / "stage2_costs.json"); v0 = L(STAGE / "results_superseded_v0_pandas_float_parse/stage2_costs.json"); audit = L(out / "reproduction_check.json")
md.append("## Descriptive majority-class reference (uses the observed evaluation distribution; not available to a real deployment)\n\n" + json.dumps(mr, indent=1))
md.append(f"\n## Costs (reported separately)\n\n- **Calibration overhead:** {v0['calibration_overhead']['forward_examples']} content-free forward passes ({v0['calibration_overhead']['prompts']} unique prompts × 3 inputs), {v0['calibration_overhead']['tokens']} prompt tokens, {v0['calibration_overhead']['seconds']:.2f} s (first run; the rerun after the CSV-parse fix read them from the stage-2 cache); post-hoc score adjustment for 22 prediction files {costs['posthoc_adjustment_seconds']:.1f} s. Ordinary inference is unchanged (calibration adds one subtraction per query).\n"
          f"- **Reuse audit (not part of calibration; verification only):** full re-scoring of 8 unique prompts × (900 + 2259): {v0['reuse_audit_rescoring']['forward_examples']} forward passes, {v0['reuse_audit_rescoring']['tokens']} tokens, {v0['reuse_audit_rescoring']['seconds']:.0f} s (measured in the first run, whose scoring is what the stage-2 cache holds; the rerun after the CSV-parse fix re-used that cache: {costs['reuse_audit_rescoring']['cache_hits']} cache hits, {costs['reuse_audit_rescoring']['seconds']:.0f} s); max |Δ log-prob| vs stage-1 saved scores = {max(v['max_abs_diff_logprob'] for v in audit.values()):.2e}; uncalibrated prediction flips = {sum(v['uncalibrated_prediction_flips_vs_original'] for v in audit.values())}.\n- Peak GPU memory {costs['torch_peak_mem_gb']:.2f} GB.")
(out / "summary_stage2.md").write_text("\n".join(md) + "\n"); json.dump(res, open(out / "summary_stage2.json", "w"), indent=1, default=float); print("written summary_stage2.md")
