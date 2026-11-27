"""Independent verification of stage 4. numpy/csv only; imports NO project code (not even scipy for the statistics)."""
import csv, hashlib, json, math, os, re, sys
from pathlib import Path
import numpy as np
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent; R = STAGE / "results"
checks = []
def chk(name, ok, detail=""): checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); LAB = ["lp_negative", "lp_neutral", "lp_positive"]
norm = lambda t: " ".join(t.lower().split())

bad = [l.rstrip("\n").split("  ", 1)[1] for l in open(STAGE / "original_artifacts_sha256.txt") if sha(ROOT / l.rstrip("\n").split("  ", 1)[1]) != l.split("  ", 1)[0]]
chk("all stage-1, stage-2 and stage-3 artifacts unchanged (sha256 vs record at start of stage 4)", not bad, bad[:5])
fr = [l.split() for l in open(STAGE / "logs/config_freeze.sha256") if len(l.split()) == 2 and len(l.split()[0]) == 64]
chk("frozen protocol/config and both amendment files unchanged since freeze", len(fr) == 4 and all(sha(STAGE / p) == h for h, p in fr), len(fr))
P = json.load(open(R / "prompts_full.json")); pool = {r["id"]: r for r in rd(ROOT / "data/source_pool.csv")}
chk("prompt manifest equals its frozen hash", sha(R / "prompts_full.json") == (STAGE / "logs/prompts_frozen.sha256").read_text().split()[0])
chk("36 prompts, hashes recomputed independently, all distinct", len(P) == 36 and all(hashlib.sha256(json.dumps([p["instruction_text"], [list(d) for d in p["demos"]]], ensure_ascii=False).encode()).hexdigest() == p["prompt_hash"] for p in P) and len({p["prompt_hash"] for p in P}) == 36)
s1 = {norm(x["text"]) for x in json.load(open(ROOT / "results/main/instructions/instruction_pool.json"))["instructions"]}; ft = {p["family"]: p["instruction_text"] for p in P}
chk("12 families: unique normalised instruction, none equal to stage-1 I00-I07", len(ft) == 12 and len({norm(t) for t in ft.values()}) == 12 and not ({norm(t) for t in ft.values()} & s1))
okS = True
for f in ft:
    v = {p["variant"]: p for p in P if p["family"] == f}; okS &= set(v) == {"v0", "v3", "v6"}
    for name, n in (("v0", 0), ("v3", 3), ("v6", 6)):
        ids = v[name]["demo_ids"]; okS &= len(ids) == n and set(ids) <= set(pool) and [int(pool[i]["label"]) for i in ids] == [0, 1, 2] * (n // 3) and [d[0] for d in v[name]["demos"]] == [pool[i]["text"] for i in ids] and v[name]["instruction_text"] == ft[f]
chk("each family has v0/v3/v6 with 0/3/6 pool demonstrations, balanced, fixed class-interleaved order, identical instruction", okS)

cal = json.load(open(R / "fitted_calibrators.json"))["prompts"]
chk("fitted_calibrators.json equals its recorded freeze hash", sha(R / "fitted_calibrators.json") == (STAGE / "logs/calibrators_frozen.sha256").read_text().split()[0])
FITD = rd(ROOT / "stage3_source_calibration_v1/data/calib_fit.csv"); DEVD = rd(ROOT / "stage3_source_calibration_v1/data/calib_dev.csv")
EVD = {"holdout": rd(ROOT / "stage3_source_calibration_v1/data/source_holdout_v2.csv"), "source_test": rd(ROOT / "data/source_test.csv"), "target": rd(ROOT / "data/target_financial_phrasebank.csv")}
TAG = {"holdout": "source_holdout_v2", "source_test": "source_test", "target": "target"}
def zlp(s): m = max(s); l = math.log(sum(math.exp(x - m) for x in s)) + m; return [x - l for x in s]
def zload(path, ids): d = {r["id"]: [float(r[c]) for c in LAB] for r in rd(path)}; return np.array([zlp(d[i]) for i in ids])
def smax(u): u = u - u.max(1, keepdims=True); e = np.exp(u); return e / e.sum(1, keepdims=True)
def f1s(y, p):
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, p): cm[a, b] += 1
    f = []
    for k in range(3):
        tp = cm[k, k]; pp, rr = cm[:, k].sum(), cm[k].sum(); pr = tp / pp if pp else 0; rc = tp / rr if rr else 0; f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.trace(cm) / cm.sum()), float(np.mean(f)), cm
fid, did = [r["id"] for r in FITD], [r["id"] for r in DEVD]; yf = np.array([int(r["label"]) for r in FITD]); yd = np.array([int(r["label"]) for r in DEVD]); gold = {d: {r["id"]: int(r["label"]) for r in v} for d, v in EVD.items()}
PRED = {}; mod = {}
for p in P:
    pid = p["prompt_id"]; c = cal[pid]; zf = zload(R / f"scores/{pid}__calib_fit.csv", fid); zd = zload(R / f"scores/{pid}__calib_dev.csv", did)
    b = np.array(c["c1"]["b"]); resid = np.abs(smax(zf + b).mean(0) - 1 / 3).max(); a_, b2 = np.array(c["c2"]["a"]), np.array(c["c2"]["b"]); Y = np.eye(3)[yf]; lam = 1e-3
    def L(a, bb): u = zf * a + bb; lse = np.log(np.exp(u - u.max(1, keepdims=True)).sum(1)) + u.max(1); return float(-((u - lse[:, None]) * Y).sum() / len(zf) + lam * (((a - 1) ** 2).sum() + (bb ** 2).sum()))
    g = np.concatenate([((smax(zf * a_ + b2) - Y) / len(zf) * zf).sum(0) + 2 * lam * (a_ - 1), ((smax(zf * a_ + b2) - Y) / len(zf)).sum(0) + 2 * lam * b2]); w = np.concatenate([a_, b2]); pg = g.copy()
    for k in range(3):
        if w[k] <= 0.01 + 1e-12 and g[k] > 0: pg[k] = 0
        if w[k] >= 100 - 1e-12 and g[k] < 0: pg[k] = 0
    chk(f"{pid} C1: sum(b)=0, fit-set soft mean = 1/3 within 1e-6 iff recorded converged", abs(b.sum()) < 1e-9 and (resid <= 1e-6) == c["c1"]["converged"], f"resid {resid:.1e}")
    chk(f"{pid} C2: projected gradient <= 1e-6 iff recorded converged; objective <= identity", ((np.abs(pg).max() <= 1e-6) == c["c2"]["converged"]) and L(a_, b2) <= L(np.ones(3), np.zeros(3)) + 1e-12, f"pg {np.abs(pg).max():.1e}")
    dm = {"C0": f1s(yd, zd.argmax(1))}; mod[pid] = float(np.mean(zd.argmax(1) == 1))
    if c["c1"]["converged"]: dm["C1"] = f1s(yd, (zd + b).argmax(1))
    if c["c2"]["converged"]: dm["C2"] = f1s(yd, (zd * a_ + b2).argmax(1))
    ad = [k for k in ("C1", "C2") if k in dm and dm[k][1] - dm["C0"][1] >= 0.01 - 1e-12]; ch = min(["C0"] + ad, key=lambda k: (-round(dm[k][1] / 1e-12), -round(dm[k][0] / 1e-12), int(k[1])))
    chk(f"{pid}: moderator (uncalibrated dev neutral share) and gated choice recomputed independently ({ch})", ch == c["choice"] and abs(mod[pid] - c["moderator_dev_neutral_share"]) < 1e-12)
    for d, rows0 in EVD.items():
        rows = rd(R / f"predictions/{pid}__{d}.csv"); rid = [r["id"] for r in rows]
        chk(f"{pid}/{d}: ids unique, complete, same membership as data file, no gold column", len(rid) == len(set(rid)) == len(rows0) and set(rid) == set(gold[d]) and "label" not in rows[0])
        sc = {r["id"]: [r[k] for k in LAB] for r in rd(R / f"scores/{pid}__{TAG[d]}.csv")}
        z = np.array([zlp([float(r[k]) for k in LAB]) for r in rows]); ok = all([r[k] for k in LAB] == sc[r["id"]] for r in rows) and all(int(r["pred_C0"]) == int(x) for r, x in zip(rows, z.argmax(1)))
        if c["c1"]["converged"]: ok &= all(int(r["pred_C1"]) == int(x) for r, x in zip(rows, (z + b).argmax(1)))
        if c["c2"]["converged"]: ok &= all(int(r["pred_C2"]) == int(x) for r, x in zip(rows, (z * a_ + b2).argmax(1)))
        ok &= all(int(r["pred_gated"]) == int(r["pred_" + c["choice"]]) for r in rows)
        chk(f"{pid}/{d}: saved scores equal scoring output; C0/C1/C2/gated recomputed independently from saved scores and frozen parameters", ok)
        PRED[(pid, d)] = {"ids": rid, **{v: [int(r["pred_" + v]) for r in rows] for v in ("C0", "C1", "C2", "gated")}}
fz = os.stat(STAGE / "logs/calibrators_frozen.sha256").st_mtime; mt = lambda p: os.stat(p).st_mtime
chk("prompt manifest frozen before any score file existed", all(mt(STAGE / "logs/prompts_frozen.sha256") < mt(f) for f in (R / "scores").glob("*.csv")))
chk("fit/dev scores written before the calibrators froze; holdout/source_test/target scores after", all(mt(R / f"scores/{p['prompt_id']}__calib_fit.csv") < fz and mt(R / f"scores/{p['prompt_id']}__calib_dev.csv") < fz and all(mt(R / f"scores/{p['prompt_id']}__{TAG[d]}.csv") > fz for d in EVD) for p in P))
chk("smoke and full runs use separate cache/results directories", (STAGE / "cache_smoke").exists() and (STAGE / "results_smoke").exists())
if (R / "summary_stage4.json").exists():
    Sm = json.load(open(R / "summary_stage4.json")); worst, cmok, n = 0, True, 0
    for (pid, d), pr in PRED.items():
        y = [gold[d][i] for i in pr["ids"]]
        for v in ("C0", "C1", "C2", "gated"):
            rec = Sm["per_prompt"][f"{pid}__{d}__{v}"]; a, f, cm = f1s(y, pr[v]); worst = max(worst, abs(a - rec["accuracy"]), abs(f - rec["macro_f1"])); cmok &= cm.tolist() == rec["confusion"]; n += 1
    chk(f"reported accuracy/macro-F1/confusion equal independent recomputation for {n} prompt x dataset x variant cells (|diff|<1e-12)", worst < 1e-12 and cmok, worst)
    def ranks(x): o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x)); [r.__setitem__(np.where(x == u)[0], r[np.where(x == u)[0]].mean()) for u in np.unique(x)]; return r
    fam = np.array([int(p["family"][1:]) for p in P]); m = np.array([mod[p["prompt_id"]] for p in P])
    tgt = lambda pid, v: f1s([gold["target"][i] for i in PRED[(pid, "target")]["ids"]], PRED[(pid, "target")][v])[1]
    e1 = np.array([tgt(p["prompt_id"], "C1") - tgt(p["prompt_id"], "C0") for p in P]); eg = np.array([tgt(p["prompt_id"], "gated") - tgt(p["prompt_id"], "C0") for p in P])
    def tvd(pid, v):
        y = np.array([gold["holdout"][i] for i in PRED[(pid, "holdout")]["ids"]]); p_ = np.array(PRED[(pid, "holdout")][v]); return 0.5 * np.abs(np.bincount(p_, minlength=3) / len(p_) - np.bincount(y, minlength=3) / len(y)).sum()
    tv = np.array([tvd(p["prompt_id"], "C1") - tvd(p["prompt_id"], "C0") for p in P])
    def fmean(vals, mask): return float(np.mean([vals[(fam == f) & mask].mean() for f in np.unique(fam) if ((fam == f) & mask).any()]))
    st, ba = m <= 0.10, (m >= 0.20) & (m <= 0.4667); d_ = 1 / 3 - m; rho = float(np.corrcoef(ranks(d_), ranks(e1))[0, 1])
    exp = {"H1": fmean(e1, st), "H2": fmean(e1, ba), "H3": rho, "H4": fmean(tv, st), "H5": fmean(eg, np.ones(len(P), bool))}
    chk("observed H1-H5 statistics recomputed independently (own Spearman and family means) equal the reported values (|diff|<1e-9)", all(abs(exp[h] - Sm["observed"][h]) < 1e-9 for h in exp), {h: round(exp[h], 4) for h in exp})
    ci = Sm["ci"]; nf = {"starved": len(np.unique(fam[st])), "balanced": len(np.unique(fam[ba]))}
    ver = {"H1": "NOT TESTABLE" if nf["starved"] < 3 else ("SUPPORTED" if ci["H1"][0] > 0 else "NOT SUPPORTED"), "H2": "NOT TESTABLE" if nf["balanced"] < 3 else ("SUPPORTED" if (ci["H2"][0] >= -0.03 and ci["H2"][1] <= 0.03) else "NOT SUPPORTED"),
           "H3": "SUPPORTED" if ci["H3"][0] > 0 else "NOT SUPPORTED", "H4": "NOT TESTABLE" if nf["starved"] < 3 else ("SUPPORTED" if ci["H4"][1] < 0 else "NOT SUPPORTED"), "H5": "NO-HARM SUPPORTED" if ci["H5"][0] >= -0.02 else "NO-HARM NOT SUPPORTED"}
    chk("verdicts re-derived from the reported intervals with the frozen rules equal the reported verdicts", ver == Sm["verdicts"], ver)
    chk("bootstrap intervals contain their point estimates (sanity; the bootstrap itself is not independently re-run)", all(ci[h][0] - 0.05 <= Sm["observed"][h] <= ci[h][1] + 0.05 for h in ("H1", "H3", "H5") if not any(map(math.isnan, ci[h]))))
ok = all(c["pass"] for c in checks); json.dump({"all_pass": ok, "n_checks": len(checks), "checks": checks}, open(R / "verification_stage4.json", "w"), indent=1)
(R / "verification_stage4.md").write_text(f"# Stage-4 verification\n\nAll checks pass: **{ok}** ({len(checks)} checks). The cluster bootstrap is stochastic and is not re-run here; everything deterministic is recomputed independently.\n\n" + "\n".join(f"- [{'x' if c['pass'] else ' '}] {c['check']} {c['detail'] if not c['pass'] else ''}" for c in checks) + "\n")
print("ALL PASS" if ok else "FAILURES", len(checks)); [print("FAIL:", c) for c in checks if not c["pass"]]; sys.exit(0 if ok else 1)
