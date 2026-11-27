"""Stage 3 analysis. Gold labels are joined by stable id here only. Bootstraps follow docs/PROTOCOL_STAGE3.md section 8 exactly."""
import json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src"))
import numpy as np, pandas as pd, yaml
from scipy.special import softmax
import calib3 as C

cfg = yaml.safe_load(open(STAGE / "configs/calibration_stage3.yaml")); R = STAGE / "results"; LAB = ["lp_negative", "lp_neutral", "lp_positive"]; NAMES = C.LABELS
DS = {"source_holdout_v2": STAGE / "data/source_holdout_v2.csv", "source_test": ROOT / "data/source_test.csv", "target": ROOT / "data/target_financial_phrasebank.csv"}
DATA = {d: pd.read_csv(p, usecols=["id", "label"]) for d, p in DS.items()}
man = json.load(open(R / "prompt_manifest_stage3.json")); prompts = json.load(open(R / "prompts_full.json")); cal = json.load(open(R / "fitted_calibrators.json"))["prompts"]
VARS = ["C0", "C1", "C2", "gated"]; PID = [p["prompt_id"] for p in prompts]
PRED = {(pid, d): pd.read_csv(R / f"predictions/{pid}__{d}.csv", float_precision="round_trip").set_index("id").loc[DATA[d].id] for pid in PID for d in DS}
read_lp = lambda path, ids: pd.read_csv(path, float_precision="round_trip").set_index("id").loc[ids][LAB].values
LP = {(pid, d): PRED[(pid, d)][LAB].values for pid in PID for d in DS}
FIT, DEV = pd.read_csv(STAGE / "data/calib_fit.csv", usecols=["id", "label"]), pd.read_csv(STAGE / "data/calib_dev.csv", usecols=["id", "label"])
ZFIT = {pid: C.to_z(read_lp(R / f"scores/{pid}__calib_fit.csv", FIT.id)) for pid in PID}; ZDEV = {pid: C.to_z(read_lp(R / f"scores/{pid}__calib_dev.csv", DEV.id)) for pid in PID}


def vpred(pid, d, v):
    p = PRED[(pid, d)][f"pred_{v}"].values; return None if (p < 0).any() else p


def cm_metrics(cm):
    tp = np.diag(cm).astype(float); pp, rr = cm.sum(0), cm.sum(1)
    pr = np.divide(tp, pp, out=np.zeros(3), where=pp > 0); rc = np.divide(tp, rr, out=np.zeros(3), where=rr > 0); f = np.divide(2 * pr * rc, pr + rc, out=np.zeros(3), where=(pr + rc) > 0)
    return tp.sum() / cm.sum(), f.mean(), rc, f


def wcm(w, y, p):
    return np.bincount(y * 3 + p, weights=w, minlength=9).reshape(3, 3)


def boot_fixed(W, y, p):
    """W: (R,n) multinomial counts; fixed predictions p -> dict of (R,) arrays."""
    cm = np.stack([[W @ ((y == g) & (p == c)) for c in range(3)] for g in range(3)]); tp = np.einsum("iir->ir", cm); pp, rr = cm.sum(0), cm.sum(1)
    pr = np.divide(tp, pp, out=np.zeros_like(tp, dtype=float), where=pp > 0); rc = np.divide(tp, rr, out=np.zeros_like(tp, dtype=float), where=rr > 0)
    f = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0)
    return {"acc": tp.sum(0) / W.sum(1), "macro_f1": f.mean(0), **{f"recall_{NAMES[k]}": rc[k] for k in range(3)}}


ci = lambda x: f"{np.mean(x):+.3f} [{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
KEYS = ["acc", "macro_f1", "recall_negative", "recall_neutral", "recall_positive"]
res = {"per_prompt": {}, "bootstrap_conditional": {}, "nested_a": {}, "nested_b": {}, "q4": {}, "readings": {}}
md = ["# Stage 3 (srccal-v1) results — source-only calibration of frozen prompts\n",
      "Variants: **C0** uncalibrated; **C1** prior matching (uniform source prior); **C2** vector scaling (fit on `calib_fit`, λ=1e-3); **gated** = source-gated choice per prompt (dev adoption threshold 0.01, fallback C0). "
      "`source_holdout_v2` is a **source-generalization check** (fresh for calibration); `source_test` was seen in earlier stages; **target results are exploratory** (previous target results motivated this stage; no untouched-target claim). "
      "Evidence units: 8 distinct prompts from 3 instruction families (not independent). Intervals never include prompt-proposal, demonstration-sampling or search uncertainty.\n"]
# ---- prompt/condition reconciliation ----
md.append("## Conditions → prompts\n\n| prompt | conditions | instruction | #demos | gated choice (dev) | C1 conv | C2 conv | dev macro-F1 C0/C1/C2 |\n|---|---|---|---|---|---|---|---|")
for p in prompts:
    c = cal[p["prompt_id"]]; dm = c["dev_metrics"]
    md.append(f"| {p['prompt_id']} | {', '.join(p['conditions'])} | {p['instruction_id']} | {len(p['demo_ids'])} | **{c['choice']}** | {c['c1']['converged']} | {c['c2']['converged']} | " + " / ".join(f"{dm[k]['macro_f1']:.3f}" if k in dm else "FAILED" for k in ("C0", "C1", "C2")) + " |")
# ---- per prompt metrics ----
S = {}
for d in DS:
    y = DATA[d].label.values
    for pid in PID:
        for v in VARS:
            p = vpred(pid, d, v); S[(pid, d, v)] = None if p is None else C.summarize(y, p)
res["per_prompt"] = {f"{k[0]}__{k[1]}__{k[2]}": v for k, v in S.items()}
mr = {d: {"counts": np.bincount(DATA[d].label.values, minlength=3).tolist()} for d in DS}
for d in DS:
    cnt = np.array(mr[d]["counts"]); ks = np.where(cnt == cnt.max())[0]; mr[d]["constant_predictors"] = {NAMES[k]: {"accuracy": C.summarize(DATA[d].label.values, np.full(len(DATA[d]), k))["accuracy"], "macro_f1": C.summarize(DATA[d].label.values, np.full(len(DATA[d]), k))["macro_f1"]} for k in ks}
for d in DS:
    md.append(f"\n## {d} (n={len(DATA[d])}" + ("; class-balanced" if d != "target" else "; natural distribution, 61.4% neutral") + ")\n\n| prompt | variant | acc | macro-F1 | recall neg/neu/pos | hard predicted share neg/neu/pos | TV(pred,gold) | soft mean prob neg/neu/pos |\n|---|---|---|---|---|---|---|---|")
    for pid in PID:
        for v in VARS:
            s = S[(pid, d, v)]
            if s is None: md.append(f"| {pid} | {v} | FAILED | | | | | |"); continue
            z = C.to_z(LP[(pid, d)]); zz = {"C0": z, "C1": None if not cal[pid]["c1"]["converged"] else C.apply_c1(z, cal[pid]["c1"]["b"]), "C2": None if not cal[pid]["c2"]["converged"] else C.apply_c2(z, cal[pid]["c2"]["a"], cal[pid]["c2"]["b"])}
            zv = zz[cal[pid]["choice"] if v == "gated" else v]; soft = softmax(zv, axis=1).mean(0)
            md.append(f"| {pid} | {v}{' (=' + cal[pid]['choice'] + ')' if v == 'gated' else ''} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {np.round(s['recall'], 3).tolist()} | {np.round(s['predicted_share'], 3).tolist()} | {s['tv_pred_vs_gold']:.3f} | {np.round(soft, 3).tolist()} |")
            res["q4"][f"{pid}__{d}__{v}"] = {"soft_mean": soft.tolist(), "hard_share": s["predicted_share"], "macro_f1": s["macro_f1"], "accuracy": s["accuracy"]}
    md.append(f"\nMajority reference (descriptive; uses the observed evaluation distribution, unavailable at deployment): {json.dumps(mr[d])}")
# ---- Q4 separate checks ----
md.append("\n## Q4: does prior matching hold out of sample, change hard shares, and improve classification? (three separate measurements)\n")
md.append("**(a) soft mean predicted distribution vs uniform π (C1): max |mean softmax − 1/3| per dataset**\n\n| prompt | fit | dev | holdout | source_test | target |\n|---|---|---|---|---|---|")
for pid in PID:
    if not cal[pid]["c1"]["converged"]: md.append(f"| {pid} | FAILED | | | | |"); continue
    b = cal[pid]["c1"]["b"]; vals = [np.abs(softmax(ZFIT[pid] + b, axis=1).mean(0) - C.PI).max(), np.abs(softmax(ZDEV[pid] + b, axis=1).mean(0) - C.PI).max()] + [np.abs(softmax(C.to_z(LP[(pid, d)]) + b, axis=1).mean(0) - C.PI).max() for d in DS]
    md.append(f"| {pid} | " + " | ".join(f"{v:.4f}" for v in vals) + " |"); res["q4"][f"{pid}__soft_marginal_dev_from_pi"] = vals
md.append("\n**(b) hard (argmax) neutral-prediction share, C0 → C1 (gold neutral share: 0.333 on source sets, 0.614 on target)**\n\n| prompt | holdout | source_test | target |\n|---|---|---|---|")
for pid in PID:
    row = [f"{S[(pid, d, 'C0')]['predicted_share'][1]:.3f} → " + (f"{S[(pid, d, 'C1')]['predicted_share'][1]:.3f}" if S[(pid, d, 'C1')] else "FAILED") for d in DS]; md.append(f"| {pid} | " + " | ".join(row) + " |")
md.append("\n(c) classification change is in the per-dataset tables above and the paired intervals below; nothing in (a)/(b) is read as evidence for (c).\n")
# ---- conditional bootstrap ----
Bc = cfg["bootstrap"]["conditional"]; rng = np.random.default_rng(Bc["seed"])
md.append(f"## Paired test-example bootstrap, variant − C0 (R={Bc['R']}; evaluation examples only; calibrators and gated choice fixed)\n")
for d in DS:
    y = DATA[d].label.values; W = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), size=Bc["R"]).astype(float)
    md.append(f"\n**{d}**\n\n| prompt | variant | Δacc | Δmacro-F1 | Δrecall neg | Δrecall neu | Δrecall pos |\n|---|---|---|---|---|---|---|")
    for pid in PID:
        b0 = boot_fixed(W, y, vpred(pid, d, "C0"))
        for v in ("C1", "C2", "gated"):
            p = vpred(pid, d, v)
            if p is None: md.append(f"| {pid} | {v} | FAILED | | | | |"); continue
            bv = boot_fixed(W, y, p); dl = {k: bv[k] - b0[k] for k in KEYS}; res["bootstrap_conditional"][f"{pid}__{d}__{v}"] = {k: [float(x.mean()), *np.percentile(x, [2.5, 97.5]).tolist()] for k, x in dl.items()}
            md.append(f"| {pid} | {v} | " + " | ".join(ci(dl[k]) for k in KEYS) + " |")
# ---- nested bootstraps ----
Bn = cfg["bootstrap"]["nested"]; rng = np.random.default_rng(Bn["seed"]); Rn = Bn["R"]; t0 = time.time(); fit_idx = {k: np.where(FIT.label.values == k)[0] for k in range(3)}
acc = {(pid, d, v, "a"): {k: [] for k in KEYS} for pid in PID for d in DS for v in ("C1", "C2")}; accb = {(pid, d): {k: [] for k in KEYS} for pid in PID for d in DS}; fails = {pid: {"C1": 0, "C2": 0} for pid in PID}; chosen_counts = {pid: {"C0": 0, "C1": 0, "C2": 0} for pid in PID}
EVAL = {d: {pid: (C.to_z(LP[(pid, d)]), vpred(pid, d, "C0")) for pid in PID} for d in DS}
for r in range(Rn):
    Wd = {d: np.bincount(rng.integers(0, len(DATA[d]), len(DATA[d])), minlength=len(DATA[d])).astype(float) for d in DS}      # paired across prompts within a replicate
    fi = np.concatenate([rng.choice(fit_idx[k], 500, replace=True) for k in range(3)]); di = rng.integers(0, len(DEV), len(DEV)); wdev = np.bincount(di, minlength=len(DEV)).astype(float)
    for pid in PID:
        zf, yf = ZFIT[pid][fi], FIT.label.values[fi]; c1 = C.fit_prior_match(zf); c2 = C.fit_vector_scale(zf, yf); fails[pid]["C1"] += not c1["converged"]; fails[pid]["C2"] += not c2["converged"]
        zd, yd = ZDEV[pid], DEV.label.values; devm = {}; 
        dp = {"C0": C.predict(zd)}
        if c1["converged"]: dp["C1"] = C.predict(C.apply_c1(zd, c1["b"]))
        if c2["converged"]: dp["C2"] = C.predict(C.apply_c2(zd, c2["a"], c2["b"]))
        for k, p in dp.items():
            a_, f_, _, _ = cm_metrics(wcm(wdev, yd, p)); devm[k] = {"macro_f1": f_, "accuracy": a_}
        choice, _ = C.gated_choice(devm, {"C1": c1["converged"], "C2": c2["converged"]}, cfg["source_gate"]["delta_adopt"]); chosen_counts[pid][choice] += 1
        for d in DS:
            z, p0 = EVAL[d][pid]; y = DATA[d].label.values; m0 = cm_metrics(wcm(Wd[d], y, p0)); pv = {"C0": p0}
            if c1["converged"]: pv["C1"] = C.predict(C.apply_c1(z, c1["b"]))
            if c2["converged"]: pv["C2"] = C.predict(C.apply_c2(z, c2["a"], c2["b"]))
            mm = {k: cm_metrics(wcm(Wd[d], y, p)) for k, p in pv.items()}
            vec = lambda m: [m[0], m[1], *m[2]]
            for v in ("C1", "C2"):
                if v in mm:
                    for k, x, x0 in zip(KEYS, vec(mm[v]), vec(m0)): acc[(pid, d, v, "a")][k].append(x - x0)
            for k, x, x0 in zip(KEYS, vec(mm[choice]), vec(m0)): accb[(pid, d)][k].append(x - x0)
res["nested_seconds"] = time.time() - t0; res["nested_failures"] = fails; res["nested_b_choice_counts"] = chosen_counts
md.append(f"\n## Nested bootstraps (R={Rn}, seed {Bn['seed']}; {res['nested_seconds']:.0f} s)\n\n**Nested-A** resamples calib_fit stratified within class and REFITS C1/C2, plus evaluation examples; dev is not resampled, the gated choice is not repeated. **Nested-B** additionally resamples calib_dev and REPEATS the gated choice. "
          "They add calibrator-estimation (A) and fit-set + dev-set + gate-selection (B) variability; they exclude proposal/demo/search uncertainty, the particular split draw, label noise and prompt dependence. Refit non-convergences per prompt: " + json.dumps(fails) + ". Nested-B choice frequencies (C0/C1/C2 over replicates): " + json.dumps(chosen_counts) + "\n")
for d in DS:
    md.append(f"\n**{d} — Nested-A (refit C1/C2) and Nested-B (gated pipeline), Δ vs C0**\n\n| prompt | which | Δacc | Δmacro-F1 | Δrecall neu |\n|---|---|---|---|---|")
    for pid in PID:
        for v in ("C1", "C2"):
            x = acc[(pid, d, v, "a")]
            if x["acc"]: md.append(f"| {pid} | A:{v} | {ci(x['acc'])} | {ci(x['macro_f1'])} | {ci(x['recall_neutral'])} |"); res["nested_a"][f"{pid}__{d}__{v}"] = {k: [float(np.mean(a)), *np.percentile(a, [2.5, 97.5]).tolist()] for k, a in x.items()}
        x = accb[(pid, d)]; md.append(f"| {pid} | B:gated | {ci(x['acc'])} | {ci(x['macro_f1'])} | {ci(x['recall_neutral'])} |"); res["nested_b"][f"{pid}__{d}"] = {k: [float(np.mean(a)), *np.percentile(a, [2.5, 97.5]).tolist()] for k, a in x.items()}
# ---- pre-declared readings ----
md.append("\n## Pre-declared readings (not hypothesis tests)\n\n**Q1 (holdout)**: supported for (prompt, calibrator) iff TV(hard shares, gold) decreases AND macro-F1 change ≥ −0.01.\n\n| prompt | C1: ΔTV / Δmacro-F1 → Q1 | C2: ΔTV / Δmacro-F1 → Q1 |\n|---|---|---|")
q1 = {}
for pid in PID:
    row = []
    for v in ("C1", "C2"):
        s0, sv = S[(pid, "source_holdout_v2", "C0")], S[(pid, "source_holdout_v2", v)]
        if sv is None: row.append("FAILED"); q1[(pid, v)] = False; continue
        dtv, df1 = sv["tv_pred_vs_gold"] - s0["tv_pred_vs_gold"], sv["macro_f1"] - s0["macro_f1"]; q1[(pid, v)] = bool(dtv < 0 and df1 >= -0.01); row.append(f"{dtv:+.3f} / {df1:+.3f} → {'yes' if q1[(pid, v)] else 'no'}")
    md.append(f"| {pid} | " + " | ".join(row) + " |")
md.append("\n**Q2 (target, exploratory)**: supported only if target macro-F1 improves with conditional-CI lower bound > 0 for ≥5 of the 8 prompts AND Q1 holds for them.\n")
for v in ("C1", "C2", "gated"):
    pos = [pid for pid in PID if f"{pid}__target__{v}" in res["bootstrap_conditional"] and res["bootstrap_conditional"][f"{pid}__target__{v}"]["macro_f1"][1] > 0]
    both = [pid for pid in pos if v == "gated" or q1[(pid, v)]]; res["readings"][f"Q2_{v}"] = {"prompts_with_positive_lower_bound": pos, "also_Q1": both, "supported": len(both) >= 5}
    md.append(f"- {v}: target macro-F1 CI lower bound > 0 for {len(pos)}/8 prompts {pos}; also satisfying Q1: {len(both)} → Q2 {'supported' if len(both) >= 5 else 'NOT supported'} (dependence caveat: 8 prompts, 3 instruction families).")
md.append("\n**Q3 (gated choice vs C0 per condition; conditions share prompts)**\n\n| condition | prompt | choice | holdout macro-F1 C0 → gated | target macro-F1 C0 → gated | target acc C0 → gated |\n|---|---|---|---|---|---|")
p2c = {r["condition"]: r["prompt_id"] for r in man["condition_to_prompt"]}
for cnd, pid in p2c.items():
    h0, hg, t0_, tg = S[(pid, "source_holdout_v2", "C0")], S[(pid, "source_holdout_v2", "gated")], S[(pid, "target", "C0")], S[(pid, "target", "gated")]
    md.append(f"| {cnd} | {pid} | {cal[pid]['choice']} | {h0['macro_f1']:.3f} → {hg['macro_f1']:.3f} | {t0_['macro_f1']:.3f} → {tg['macro_f1']:.3f} | {t0_['accuracy']:.3f} → {tg['accuracy']:.3f} |")
# ---- condition-level mean ± sd ----
md.append("\n## Condition-level (A–E) — per seed and mean ± sample SD; duplicates flagged (B = D_seed1 = D_seed2 = E_seed1)\n")
GR = {"A": ["A"], "B": ["B"], "C": [f"C_seed{s}" for s in range(3)], "D": [f"D_seed{s}" for s in range(3)], "E": [f"E_seed{s}" for s in range(3)]}
for d in DS:
    md.append(f"\n**{d} macro-F1 (acc)**\n\n| Cond | variant | per seed | mean ± sd | note |\n|---|---|---|---|---|")
    for g, cs in GR.items():
        for v in VARS:
            f = np.array([S[(p2c[c], d, v)]["macro_f1"] if S[(p2c[c], d, v)] else np.nan for c in cs]); a = np.array([S[(p2c[c], d, v)]["accuracy"] if S[(p2c[c], d, v)] else np.nan for c in cs])
            uq = len({p2c[c] for c in cs}); sd = f"{np.nanmean(f):.4f} ± {np.nanstd(f, ddof=1):.4f}" if len(cs) > 1 else f"{f[0]:.4f} (single run)"
            md.append(f"| {g} | {v} | " + "; ".join(f"{x:.3f} ({y_:.3f})" for x, y_ in zip(f, a)) + f" | {sd} | {uq} distinct prompt(s) over {len(cs)} conditions{' — duplicates, not independent' if uq < len(cs) else ''} |")
# ---- costs ----
sc_ = json.load(open(R / "scoring_costs.json"))
md.append("\n## Costs (reported separately)\n\n"
          f"- **Fitting** (8 prompts, C1+C2 on 1500 fit examples): C1 {sum(cal[p]['fit_seconds']['C1'] for p in PID):.3f} s, C2 {sum(cal[p]['fit_seconds']['C2'] for p in PID):.3f} s total.\n"
          f"- **Extra scoring for calibration** (fit/dev/holdout; not needed by C0): fit {sc_['fit']['forward_examples']} forwards / {sc_['fit']['tokens']} tokens / {sc_['fit']['seconds']:.0f} s; dev {sc_['dev']['forward_examples']} / {sc_['dev']['tokens']} / {sc_['dev']['seconds']:.0f} s; holdout {sc_['source_holdout_v2']['forward_examples']} / {sc_['source_holdout_v2']['tokens']} / {sc_['source_holdout_v2']['seconds']:.0f} s.\n"
          f"- **Applying calibrators** to all prompts and datasets: {sc_['apply_seconds_all_prompts_all_datasets']:.2f} s (per query: C1 one vector add; C2 one multiply-add; ordinary inference unchanged). Stage-1 saved scores were re-used for source_test and target (no re-scoring).\n"
          f"- Peak GPU memory {max(sc_['torch_peak_mem_gb'], sc_['torch_peak_mem_gb_holdout_run']):.2f} GB; nested bootstraps {res['nested_seconds']:.0f} s CPU.")
json.dump(res, open(R / "summary_stage3.json", "w"), indent=1, default=float)
# confusion matrices file
cmd = ["# Stage 3 labelled confusion matrices (rows gold, columns predicted; order negative, neutral, positive)\n"]
for d in DS:
    for pid in PID:
        for v in VARS:
            s = S[(pid, d, v)]
            if s is None: cmd.append(f"`{d} / {pid} / {v}`: FAILED\n"); continue
            cmd.append(f"`{d} / {pid} / {v}` P={np.round(s['precision'], 3).tolist()} R={np.round(s['recall'], 3).tolist()} F1={np.round(s['f1'], 3).tolist()} support={s['support']}\n\n| gold \\ pred | negative | neutral | positive |\n|---|---|---|---|")
            cmd += [f"| **{NAMES[i]}** | " + " | ".join(map(str, rw)) + " |" for i, rw in enumerate(s["confusion"])]; cmd.append("")
(R / "confusion_matrices_stage3.md").write_text("\n".join(cmd) + "\n"); (R / "summary_stage3.md").write_text("\n".join(md) + "\n"); print("written summary_stage3.md")
