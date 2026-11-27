"""Stage 4 analysis: per-prompt tables, frozen hypotheses H1-H5 (+ descriptive neutral-heavy stratum) with the family-cluster bootstrap (docs/PROTOCOL_REPLICATION.md s5)."""
import json, sys, time
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src")); sys.path.insert(0, str(ROOT / "stage3_source_calibration_v1/src"))
import numpy as np, pandas as pd, yaml
from scipy.special import softmax
import calib3 as C
import repl_stats as R

cfg = yaml.safe_load(open(STAGE / "configs/replication.yaml")); RES = STAGE / "results"; LAB = ["lp_negative", "lp_neutral", "lp_positive"]; NAMES = C.LABELS
DS = {"holdout": cfg["data"]["holdout"], "source_test": cfg["data"]["source_test"], "target": cfg["data"]["target"]}; TAG = {"holdout": "source_holdout_v2", "source_test": "source_test", "target": "target"}
DATA = {d: pd.read_csv(ROOT / p, usecols=["id", "label"]) for d, p in DS.items()}; FIT = pd.read_csv(ROOT / cfg["data"]["fit"], usecols=["id", "label"]); DEV = pd.read_csv(ROOT / cfg["data"]["dev"], usecols=["id", "label"])
prompts = json.load(open(RES / "prompts_full.json")); PID = [p["prompt_id"] for p in prompts]; FAM = np.array([int(p["family"][1:]) for p in prompts]); K = int(FAM.max() + 1); VARIANT = [p["variant"] for p in prompts]
cal = json.load(open(RES / "fitted_calibrators.json"))["prompts"]; M = np.array([cal[p]["moderator_dev_neutral_share"] for p in PID]); STR = R.strata(M)
PRED = {(p, d): pd.read_csv(RES / f"predictions/{p}__{d}.csv", float_precision="round_trip").set_index("id").loc[DATA[d].id] for p in PID for d in DS}
rs = lambda path, ids: pd.read_csv(path, float_precision="round_trip").set_index("id").loc[ids][LAB].values
ZFIT = {p: C.to_z(rs(RES / f"scores/{p}__calib_fit.csv", FIT.id)) for p in PID}; ZDEV = {p: C.to_z(rs(RES / f"scores/{p}__calib_dev.csv", DEV.id)) for p in PID}
ZEV = {(p, d): C.to_z(PRED[(p, d)][LAB].values) for p in PID for d in DS}
vp = lambda p, d, v: (lambda x: None if (x < 0).any() else x)(PRED[(p, d)][f"pred_{v}"].values)
S = {(p, d, v): (None if vp(p, d, v) is None else C.summarize(DATA[d].label.values, vp(p, d, v))) for p in PID for d in DS for v in ("C0", "C1", "C2", "gated")}
nan = float("nan")
dF = lambda p, d, v: nan if S[(p, d, v)] is None else S[(p, d, v)]["macro_f1"] - S[(p, d, "C0")]["macro_f1"]
dTV = lambda p, d, v: nan if S[(p, d, v)] is None else S[(p, d, v)]["tv_pred_vs_gold"] - S[(p, d, "C0")]["tv_pred_vs_gold"]
e_c1 = np.array([dF(p, "target", "C1") for p in PID]); e_g = np.array([dF(p, "target", "gated") for p in PID]); tv_c1 = np.array([dTV(p, "holdout", "C1") for p in PID])
ok = ~np.isnan(e_c1) & ~np.isnan(tv_c1)                                  # prompts whose C1 converged
assert ok.all(), "a C1 fit failed; frozen handling requires reporting (none expected)"
nfam = {k: R.n_families(FAM, v) for k, v in STR.items()}; obs = R.hypotheses(M, e_c1, tv_c1, e_g, FAM, np.ones(K))
obs["NH"] = R.family_mean(e_c1, FAM, STR["neutral_heavy"], np.ones(K))
# ---------------- family-cluster bootstrap ----------------
Bc = cfg["bootstrap"]["family_cluster"]; rng = np.random.default_rng(Bc["seed"]); fit_idx = {k: np.where(FIT.label.values == k)[0] for k in range(3)}; t0 = time.time()
def wcm(w, y, p): return np.bincount(y * 3 + p, weights=w, minlength=9).reshape(3, 3)
def mf(cm): tp = np.diag(cm).astype(float); pp, rr = cm.sum(0), cm.sum(1); pr = np.divide(tp, pp, out=np.zeros(3), where=pp > 0); rc = np.divide(tp, rr, out=np.zeros(3), where=rr > 0); f = np.divide(2 * pr * rc, pr + rc, out=np.zeros(3), where=(pr + rc) > 0); return tp.sum() / cm.sum(), f.mean()
def tvw(w, y, p): ps = np.bincount(p, weights=w, minlength=3); gs = np.bincount(y, weights=w, minlength=3); return 0.5 * np.abs(ps / ps.sum() - gs / gs.sum()).sum()
yT, yH, yD = DATA["target"].label.values, DATA["holdout"].label.values, DEV.label.values; stats = []; fails = 0
for r in range(Bc["R"]):
    mult = np.bincount(rng.integers(0, K, K), minlength=K)                     # resample FAMILIES with replacement
    fi = np.concatenate([rng.choice(fit_idx[k], 500, replace=True) for k in range(3)]); wdev = np.bincount(rng.integers(0, len(DEV), len(DEV)), minlength=len(DEV)).astype(float)
    wT = np.bincount(rng.integers(0, len(yT), len(yT)), minlength=len(yT)).astype(float); wH = np.bincount(rng.integers(0, len(yH), len(yH)), minlength=len(yH)).astype(float)
    eC1 = np.zeros(len(PID)); eG = np.zeros(len(PID)); tvC1 = np.zeros(len(PID))
    for i, p in enumerate(PID):
        zf, yf = ZFIT[p][fi], FIT.label.values[fi]; c1 = C.fit_prior_match(zf); c2 = C.fit_vector_scale(zf, yf); fails += (not c1["converged"]) + (not c2["converged"])
        zd = ZDEV[p]; dp = {"C0": C.predict(zd)}
        if c1["converged"]: dp["C1"] = C.predict(C.apply_c1(zd, c1["b"]))
        if c2["converged"]: dp["C2"] = C.predict(C.apply_c2(zd, c2["a"], c2["b"]))
        dm = {k: dict(zip(("accuracy", "macro_f1"), mf(wcm(wdev, yD, v)))) for k, v in dp.items()}; choice, _ = C.gated_choice(dm, {"C1": c1["converged"], "C2": c2["converged"]}, 0.01)
        zt, zh = ZEV[(p, "target")], ZEV[(p, "holdout")]; pt = {"C0": C.predict(zt)}; ph = {"C0": C.predict(zh)}
        if c1["converged"]: pt["C1"] = C.predict(C.apply_c1(zt, c1["b"])); ph["C1"] = C.predict(C.apply_c1(zh, c1["b"]))
        if c2["converged"]: pt["C2"] = C.predict(C.apply_c2(zt, c2["a"], c2["b"]))
        f0 = mf(wcm(wT, yT, pt["C0"]))[1]; eC1[i] = (mf(wcm(wT, yT, pt["C1"]))[1] - f0) if "C1" in pt else np.nan; eG[i] = mf(wcm(wT, yT, pt[choice]))[1] - f0
        tvC1[i] = (tvw(wH, yH, ph["C1"]) - tvw(wH, yH, ph["C0"])) if "C1" in ph else np.nan
    s = R.hypotheses(M, eC1, tvC1, eG, FAM, mult); s["NH"] = R.family_mean(eC1, FAM, STR["neutral_heavy"], mult); stats.append(s)
boot_s = time.time() - t0
ci = {h: tuple(np.nanpercentile([s[h] for s in stats], [2.5, 97.5])) for h in ("H1", "H2", "H3", "H4", "H5", "NH")}; nanfrac = {h: float(np.mean([np.isnan(s[h]) for s in stats])) for h in ci}
verd = R.verdicts(obs, ci, nfam)
# ---------------- per-prompt conditional bootstrap ----------------
rngc = np.random.default_rng(cfg["bootstrap"]["per_prompt_conditional"]["seed"]); Rc = cfg["bootstrap"]["per_prompt_conditional"]["R"]; cond = {}
def bfix(W, y, p):
    cm = np.stack([[W @ ((y == g) & (p == c)) for c in range(3)] for g in range(3)]); tp = np.einsum("iir->ir", cm); pp, rr = cm.sum(0), cm.sum(1)
    pr = np.divide(tp, pp, out=np.zeros_like(tp, dtype=float), where=pp > 0); rc = np.divide(tp, rr, out=np.zeros_like(tp, dtype=float), where=rr > 0); f = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0)
    return {"acc": tp.sum(0) / W.sum(1), "macro_f1": f.mean(0), "recall_neutral": rc[1]}
for d in DS:
    y = DATA[d].label.values; W = rngc.multinomial(len(y), np.full(len(y), 1 / len(y)), size=Rc).astype(float)
    for p in PID:
        b0 = bfix(W, y, vp(p, d, "C0"))
        for v in ("C1", "C2", "gated"):
            pv = vp(p, d, v)
            if pv is None: continue
            bv = bfix(W, y, pv); cond[f"{p}__{d}__{v}"] = {k: [float((bv[k] - b0[k]).mean()), *np.percentile(bv[k] - b0[k], [2.5, 97.5]).tolist()] for k in b0}
# ---------------- report ----------------
f3 = lambda x: f"{x:+.3f}"; ci3 = lambda t: f"[{t[0]:+.3f}, {t[1]:+.3f}]"
md = ["# Stage 4 (repl-v1) — replication of source-only calibration across 12 independent prompt families\n",
      "Calibration procedure identical to stage 3 (C0/C1/C2/gated; dev adoption threshold 0.01; fallback C0). Unit of independent evidence = **family** (12 instruction texts, 36 prompts = 3 per family). `holdout` = stage-3 `source_holdout_v2` (fresh for these prompts); `source_test` and the **target** were seen in earlier stages for other prompts, so this replicates the effect across *prompts*, not across datasets; shared model/template/dataset pair; target remains exploratory.\n",
      "## Frozen hypotheses (docs/PROTOCOL_REPLICATION.md + Amendment 1)\n", f"Strata from the uncalibrated dev hard neutral share m: starved m ≤ 0.10 ({int(STR['starved'].sum())} prompts, {nfam['starved']} families); near-balanced 0.20 ≤ m ≤ 0.4667 ({int(STR['balanced'].sum())} prompts, {nfam['balanced']} families); neutral-heavy m > 0.4667 ({int(STR['neutral_heavy'].sum())} prompts, {nfam['neutral_heavy']} families; descriptive only); middle {int((~STR['starved'] & ~STR['balanced'] & ~STR['neutral_heavy']).sum())} prompts.\n",
      "| hypothesis | estimand | observed | 95% family-cluster CI | verdict (frozen rule) |", "|---|---|---|---|---|"]
desc = {"H1": "mean Δ target macro-F1 (C1−C0), starved prompts", "H2": "mean Δ target macro-F1 (C1−C0), near-balanced prompts (must lie in [−0.03, +0.03])", "H3": "Spearman ρ(1/3 − m, Δ target macro-F1 C1−C0), all prompts",
        "H4": "mean Δ holdout TV(hard shares, gold) (C1−C0), starved prompts (must be < 0)", "H5": "mean Δ target macro-F1 (gated−C0), all prompts (no-harm if lower bound ≥ −0.02)"}
for h in ("H1", "H2", "H3", "H4", "H5"): md.append(f"| {h} | {desc[h]} | {obs[h]:+.3f} | {ci3(ci[h])} | **{verd[h]}** |")
md.append(f"| (descriptive) | mean Δ target macro-F1 (C1−C0), neutral-heavy prompts | {obs['NH']:+.3f} | {ci3(ci['NH'])} | no verdict (Amendment 1) |")
md.append(f"\nFamily-cluster bootstrap: R={Bc['R']}, seed {Bc['seed']}, {boot_s:.0f} s; refit non-convergences: {fails}; fraction of replicates with an empty stratum (NaN): {json.dumps({k: round(v, 3) for k, v in nanfrac.items()})}. "
          "It captures family-to-family variability of the proposal process, calibrator-fit variability, dev/gate-selection variability and evaluation-sample variability; it excludes shared model/template/dataset-pair effects, the split draw, demonstration-draw variability beyond one set per size per family, label noise, and the fact that stratum thresholds came from stage-3 observations. No p-values; limited power with 12 families.\n")
md.append("## Per-prompt results (macro-F1 / accuracy / hard neutral share; Δ vs C0 with conditional 95% CI)\n\n| prompt | m (dev) | stratum | gate | target C0 F1 | target C1 F1 [Δ CI] | target C2 Δ | target gated Δ | holdout C0 F1 | holdout C1 Δ [CI] | target neutral share C0→C1 |\n|---|---|---|---|---|---|---|---|---|---|---|")
for i, p in enumerate(PID):
    st = "starved" if STR["starved"][i] else "balanced" if STR["balanced"][i] else "neutral-heavy" if STR["neutral_heavy"][i] else "middle"; cT1 = cond.get(f"{p}__target__C1"); cH1 = cond.get(f"{p}__holdout__C1"); cT2 = cond.get(f"{p}__target__C2")
    md.append(f"| {p} | {M[i]:.3f} | {st} | {cal[p]['choice']} | {S[(p,'target','C0')]['macro_f1']:.3f} | {S[(p,'target','C1')]['macro_f1']:.3f} {ci3(cT1['macro_f1'][1:])} | {f3(dF(p,'target','C2'))} | {f3(e_g[i])} | {S[(p,'holdout','C0')]['macro_f1']:.3f} | {f3(dF(p,'holdout','C1'))} {ci3(cH1['macro_f1'][1:])} | {S[(p,'target','C0')]['predicted_share'][1]:.3f} → {S[(p,'target','C1')]['predicted_share'][1]:.3f} |")
md.append("\n## Family-level means (mean over the family's 3 prompts)\n\n| family | n starved/balanced/neutral-heavy | mean Δ target F1 C1 | mean Δ target F1 gated | mean Δ holdout TV C1 |\n|---|---|---|---|---|")
for f in range(K):
    ix = FAM == f; md.append(f"| F{f:02d} | {int((STR['starved'] & ix).sum())}/{int((STR['balanced'] & ix).sum())}/{int((STR['neutral_heavy'] & ix).sum())} | {f3(e_c1[ix].mean())} | {f3(e_g[ix].mean())} | {f3(tv_c1[ix].mean())} |")
# stage-3 comparison (not pooled)
c3 = json.load(open(ROOT / "stage3_source_calibration_v1/results/fitted_calibrators.json"))["prompts"]; s3 = json.load(open(ROOT / "stage3_source_calibration_v1/results/summary_stage3.json"))["bootstrap_conditional"]
md.append("\n## Comparison with stage 3 (side by side, NOT pooled)\n\n| stage-3 prompt | family | m (dev) | Δ target macro-F1 (C1−C0) |\n|---|---|---|---|")
for p, x in c3.items(): md.append(f"| {p} | {'I00' if p in ('P02','P04','P06','P07') else 'I04' if p == 'P03' else 'I07'} | {x['dev_metrics']['C0']['predicted_share'][1]:.3f} | {s3[f'{p}__target__C1']['macro_f1'][0]:+.3f} |")
# secondary: all datasets, C1/C2/gated overall means
md.append("\n## Secondary descriptive means over families (family-level means of Δ vs C0)\n\n| dataset | variant | mean Δ macro-F1 over families (all prompts) | starved prompts only | neutral-heavy only |\n|---|---|---|---|---|")
for d in DS:
    for v in ("C1", "C2", "gated"):
        vals = np.array([dF(p, d, v) for p in PID]); md.append(f"| {d} | {v} | {R.family_mean(vals, FAM, np.ones(len(PID), bool), np.ones(K)):+.3f} | {R.family_mean(vals, FAM, STR['starved'], np.ones(K)):+.3f} | {R.family_mean(vals, FAM, STR['neutral_heavy'], np.ones(K)):+.3f} |")
sc_ = json.load(open(RES / "scoring_costs.json")); fam_info = json.load(open(RES / "families.json"))
md.append(f"\n## Costs (separate)\n\n- Family generation: {fam_info['generation']['calls']} proposer calls, {fam_info['generation']['new_tokens']} generated tokens, {fam_info['generation']['seconds']:.1f} s ({fam_info['n_attempts']} attempts, {fam_info['n_rejected']} rejected: {fam_info['rejection_reasons']}).\n"
          f"- Scoring: " + "; ".join(f"{k} {v['forward_examples']} fwd / {v['tokens']} tok / {v['seconds']:.0f} s" for k, v in sc_.items() if isinstance(v, dict) and 'forward_examples' in v) + f"; apply {sc_.get('apply_seconds_all', 0):.2f} s; peak GPU {sc_['torch_peak_mem_gb']:.2f} GB.\n"
          f"- Fitting (36 prompts): C1 {sum(cal[p]['fit_seconds']['C1'] for p in PID):.3f} s, C2 {sum(cal[p]['fit_seconds']['C2'] for p in PID):.3f} s. Family-cluster bootstrap {boot_s:.0f} s CPU.")
json.dump({"observed": obs, "ci": ci, "verdicts": verd, "n_families": nfam, "nan_fraction": nanfrac, "moderators": dict(zip(PID, M.tolist())), "e_target_c1": dict(zip(PID, e_c1.tolist())), "e_target_gated": dict(zip(PID, e_g.tolist())), "tv_holdout_delta_c1": dict(zip(PID, tv_c1.tolist())),
           "per_prompt": {f"{k[0]}__{k[1]}__{k[2]}": v for k, v in S.items()}, "conditional": cond, "bootstrap_seconds": boot_s, "refit_failures": fails}, open(RES / "summary_stage4.json", "w"), indent=1, default=float)
(RES / "summary_stage4.md").write_text("\n".join(md) + "\n")
cmd = ["# Stage 4 labelled confusion matrices (rows gold, cols predicted; negative, neutral, positive)\n"]
for d in DS:
    for p in PID:
        for v in ("C0", "C1", "C2", "gated"):
            s = S[(p, d, v)]
            if s is None: cmd.append(f"`{d} / {p} / {v}`: FAILED\n"); continue
            cmd.append(f"`{d} / {p} / {v}` P={np.round(s['precision'],3).tolist()} R={np.round(s['recall'],3).tolist()} F1={np.round(s['f1'],3).tolist()} support={s['support']}\n\n| gold \\ pred | negative | neutral | positive |\n|---|---|---|---|")
            cmd += [f"| **{NAMES[i]}** | " + " | ".join(map(str, rw)) + " |" for i, rw in enumerate(s["confusion"])]; cmd.append("")
(RES / "confusion_matrices_stage4.md").write_text("\n".join(cmd) + "\n"); print("written summary_stage4.md")
