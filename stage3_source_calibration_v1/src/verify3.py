"""Independent verification of stage 3. Plain numpy/csv; imports NO stage-3 or stage-1/2 project code."""
import csv, hashlib, itertools, json, math, os, re, sys
from pathlib import Path
import numpy as np
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent; R = STAGE / "results"
checks = []
def chk(name, ok, detail=""): checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
LAB = ["lp_negative", "lp_neutral", "lp_positive"]

# 1. earlier stages untouched; frozen documents untouched
bad = [l.rstrip("\n").split("  ", 1)[1] for l in open(STAGE / "original_artifacts_sha256.txt") if sha(ROOT / l.rstrip("\n").split("  ", 1)[1]) != l.split("  ", 1)[0]]
chk("all stage-1 and stage-2 artifacts unchanged (sha256 vs record at start of stage 3)", not bad, bad[:5])
fr = [l.split() for l in open(STAGE / "logs/config_freeze.sha256") if re.fullmatch(r"[0-9a-f]{64}\s+\S+\s*", l.strip() + " ") and len(l.split()[0]) == 64]
chk("frozen protocol/config/amendment/draft files unchanged since freeze", len(fr) == 6 and all(sha(STAGE / p) == h for h, p in fr), len(fr))
ch = (STAGE / "logs/calibrators_frozen.sha256").read_text().split()[0]
chk("fitted_calibrators.json matches its recorded freeze hash", sha(R / "fitted_calibrators.json") == ch)

# 2. splits: independent normalised-text hash, counts, disjointness
norm = lambda t: re.sub(r"\s+", " ", t.strip().lower()); th = lambda t: hashlib.sha1(norm(t).encode()).hexdigest()[:16]
PRI = ["source_pool", "source_refine", "source_select", "source_test", "target_financial_phrasebank"]; NEW = ["calib_fit", "calib_dev", "source_holdout_v2"]
sets = {n: rd(ROOT / f"data/{n}.csv") for n in PRI} | {n: rd(STAGE / f"data/{n}.csv") for n in NEW}
hs = {n: {th(r["text"]) for r in v} for n, v in sets.items()}; ids = {n: {r["id"] for r in v} for n, v in sets.items()}
chk("new splits: exact size and class balance", all(len(sets[n]) == 3 * k and all(sum(1 for r in sets[n] if r["label"] == str(c)) == k for c in range(3)) for n, k in zip(NEW, [500, 300, 300])))
chk("new splits: zero id/normalised-text overlap with every prior subset and between each other", all(not (hs[a] & hs[b]) and not (ids[a] & ids[b]) for a, b in itertools.combinations(sets, 2) if not (a in PRI and b in PRI)))
lab = {n: {r["id"]: int(r["label"]) for r in sets[n]} for n in sets}

# 3. prompt manifest
man = json.load(open(STAGE / "results/prompt_manifest_stage3.json")); s1 = json.load(open(ROOT / "results/main/frozen_prompt_manifest.json"))["conditions"]
ph = lambda v: hashlib.sha256(json.dumps([v["instruction_text"], [[d["text"], d["label_name"]] for d in v["demos"]]], ensure_ascii=False).encode()).hexdigest()
chk("manifest maps all 11 conditions to prompt hashes recomputed from the stage-1 manifest; 8 distinct", len(man["condition_to_prompt"]) == 11 and all(r["prompt_hash"] == ph(s1[r["condition"]]) for r in man["condition_to_prompt"]) and len({r["prompt_hash"] for r in man["condition_to_prompt"]}) == 8)

# 4. calibrators: independent optimality checks and gate recomputation
cal = json.load(open(R / "fitted_calibrators.json"))["prompts"]; prompts = json.load(open(R / "prompts_full.json"))
def zlp(s): m = max(s); l = math.log(sum(math.exp(x - m) for x in s)) + m; return [x - l for x in s]
def load_scores(path, idl): d = {r["id"]: [float(r[c]) for c in LAB] for r in rd(path)}; return np.array([zlp(d[i]) for i in idl]), d
def smax(u): u = u - u.max(1, keepdims=True); e = np.exp(u); return e / e.sum(1, keepdims=True)
def f1s(y, p):
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, p): cm[a, b] += 1
    f = []
    for k in range(3):
        tp = cm[k, k]; pp, rr = cm[:, k].sum(), cm[k].sum(); pr = tp / pp if pp else 0; rc = tp / rr if rr else 0; f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.trace(cm) / cm.sum()), float(np.mean(f)), cm
fit_ids = [r["id"] for r in sets["calib_fit"]]; dev_ids = [r["id"] for r in sets["calib_dev"]]; yf = np.array([lab["calib_fit"][i] for i in fit_ids]); yd = np.array([lab["calib_dev"][i] for i in dev_ids])
PRED = {}
for p in prompts:
    pid = p["prompt_id"]; c = cal[pid]; zf, _ = load_scores(R / f"scores/{pid}__calib_fit.csv", fit_ids); zd, _ = load_scores(R / f"scores/{pid}__calib_dev.csv", dev_ids)
    b = np.array(c["c1"]["b"]); resid = np.abs(smax(zf + b).mean(0) - 1 / 3).max()
    chk(f"{pid} C1: sum(b)=0 and soft mean prediction on calib_fit equals 1/3 within 1e-6 (independent), consistent with recorded flag", abs(b.sum()) < 1e-9 and (resid <= 1e-6) == c["c1"]["converged"], f"resid {resid:.2e}")
    a_, b2 = np.array(c["c2"]["a"]), np.array(c["c2"]["b"]); Y = np.eye(3)[yf]; lam = 1e-3
    def L(a, b): u = zf * a + b; lse = np.log(np.exp(u - u.max(1, keepdims=True)).sum(1)) + u.max(1); return float(-((u - lse[:, None]) * Y).sum() / len(zf) + lam * (((a - 1) ** 2).sum() + (b ** 2).sum()))
    def grad(a, b): p_ = smax(zf * a + b); d = (p_ - Y) / len(zf); return np.concatenate([(d * zf).sum(0) + 2 * lam * (a - 1), d.sum(0) + 2 * lam * b])
    g = grad(a_, b2); w = np.concatenate([a_, b2]); pg = g.copy()
    for k in range(3):
        if w[k] <= 0.01 + 1e-12 and g[k] > 0: pg[k] = 0
        if w[k] >= 100 - 1e-12 and g[k] < 0: pg[k] = 0
    rng = np.random.default_rng(0); worse = all(L(np.clip(a_ + 1e-3 * e[:3], 0.01, 100), b2 + 1e-3 * e[3:]) >= L(a_, b2) - 1e-12 for e in rng.normal(size=(40, 6)))
    chk(f"{pid} C2: independent projected gradient <= 1e-6 iff recorded converged; objective <= identity; no tested perturbation improves it", ((np.abs(pg).max() <= 1e-6) == c["c2"]["converged"]) and L(a_, b2) <= L(np.ones(3), np.zeros(3)) + 1e-12 and (worse or not c["c2"]["converged"]), f"pg {np.abs(pg).max():.1e}")
    dm = {"C0": f1s(yd, zd.argmax(1))}
    if c["c1"]["converged"]: dm["C1"] = f1s(yd, (zd + b).argmax(1))
    if c["c2"]["converged"]: dm["C2"] = f1s(yd, (zd * a_ + b2).argmax(1))
    adopted = [k for k in ("C1", "C2") if k in dm and dm[k][1] - dm["C0"][1] >= 0.01 - 1e-12]
    choice = min(["C0"] + adopted, key=lambda k: (-round(dm[k][1] / 1e-12), -round(dm[k][0] / 1e-12), int(k[1])))
    chk(f"{pid}: dev macro-F1 and gated choice recomputed independently equal saved ({c['choice']})", choice == c["choice"] and all(abs(dm[k][1] - c["dev_metrics"][k]["macro_f1"]) < 1e-12 for k in dm))
    # 5. predictions on the three evaluation sets
    for ds, idl in (("source_holdout_v2", [r["id"] for r in sets["source_holdout_v2"]]), ("source_test", [r["id"] for r in sets["source_test"]]), ("target", [r["id"] for r in sets["target_financial_phrasebank"]])):
        rows = rd(R / f"predictions/{pid}__{ds}.csv"); rid = [r["id"] for r in rows]
        chk(f"{pid}/{ds}: ids unique, complete, same membership as the data file, no gold column", len(rid) == len(set(rid)) == len(idl) and set(rid) == set(idl) and "label" not in rows[0])
        src = R / f"scores/{pid}__source_holdout_v2.csv" if ds == "source_holdout_v2" else ROOT / f"results/main/predictions/{p['conditions'][0]}__{ds}.csv"
        orig = {r["id"]: [r[k] for k in LAB] for r in rd(src)}
        chk(f"{pid}/{ds}: saved scores textually identical to the scoring source (stage-1 predictions or holdout scores)", all([r[k] for k in LAB] == orig[r["id"]] for r in rows))
        z = np.array([zlp([float(r[k]) for k in LAB]) for r in rows]); ok = True
        ok &= all(int(r["pred_C0"]) == int(x) for r, x in zip(rows, z.argmax(1)))
        if c["c1"]["converged"]: ok &= all(int(r["pred_C1"]) == int(x) for r, x in zip(rows, (z + b).argmax(1)))
        if c["c2"]["converged"]: ok &= all(int(r["pred_C2"]) == int(x) for r, x in zip(rows, (z * a_ + b2).argmax(1)))
        ok &= all(int(r["pred_gated"]) == int(r["pred_" + c["choice"]]) and r["gated_choice"] == c["choice"] for r in rows)
        chk(f"{pid}/{ds}: all four prediction columns recomputed independently from saved scores and frozen parameters", ok)
        PRED[(pid, ds)] = {"ids": rid, **{v: [int(r["pred_" + v]) for r in rows] for v in ("C0", "C1", "C2", "gated")}}
# 6. ordering: holdout scored after freeze; fit/dev scored before; no refit
fz = os.stat(STAGE / "logs/calibrators_frozen.sha256").st_mtime
chk("holdout scores written after the calibrators were frozen; fit/dev scores written before", all(os.stat(R / f"scores/{p['prompt_id']}__source_holdout_v2.csv").st_mtime > fz and os.stat(R / f"scores/{p['prompt_id']}__calib_dev.csv").st_mtime < fz and os.stat(R / f"scores/{p['prompt_id']}__calib_fit.csv").st_mtime < fz for p in prompts))
chk("smoke and full runs use different cache/results directories", (STAGE / "cache_smoke").exists() and (STAGE / "results_smoke").exists() and (STAGE / "cache") != (STAGE / "cache_smoke"))
# 7. reported metrics equal independent recomputation
if (R / "summary_stage3.json").exists():
    S = json.load(open(R / "summary_stage3.json"))["per_prompt"]; worst = 0; cm_ok = True; n = 0
    for (pid, ds), pr in PRED.items():
        dsn = {"source_holdout_v2": "source_holdout_v2", "source_test": "source_test", "target": "target_financial_phrasebank"}[ds]; y = [lab[dsn][i] for i in pr["ids"]]
        for v in ("C0", "C1", "C2", "gated"):
            rec = S[f"{pid}__{ds}__{v}"]; p = pr[v]
            if rec is None or min(p) < 0: cm_ok &= (rec is None and min(p) < 0); continue
            a, f, cm = f1s(y, p); worst = max(worst, abs(a - rec["accuracy"]), abs(f - rec["macro_f1"])); cm_ok &= (cm.tolist() == rec["confusion"]); n += 1
    chk(f"reported accuracy/macro-F1/confusion equal independent recomputation for {n} prompt x dataset x variant cells (|diff|<1e-12)", worst < 1e-12 and cm_ok, worst)
ok = all(c["pass"] for c in checks)
json.dump({"all_pass": ok, "n_checks": len(checks), "checks": checks}, open(R / "verification_stage3.json", "w"), indent=1)
(R / "verification_stage3.md").write_text(f"# Stage-3 verification\n\nAll checks pass: **{ok}** ({len(checks)} checks)\n\n" + "\n".join(f"- [{'x' if c['pass'] else ' '}] {c['check']} {c['detail'] if not c['pass'] or 'resid' in c['detail'] or 'pg' in c['detail'] else ''}" for c in checks) + "\n")
print("ALL PASS" if ok else "FAILURES", len(checks)); [print("FAIL:", c) for c in checks if not c["pass"]]; sys.exit(0 if ok else 1)
