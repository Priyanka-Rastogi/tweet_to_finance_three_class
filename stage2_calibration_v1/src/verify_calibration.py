"""Independent verification of stage 2: pure-python recomputation from saved CSVs/JSON joined by stable id. Does not import any project code."""
import csv, hashlib, json, math, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
out = STAGE / "results"; L = lambda p: json.load(open(p))
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8", newline="")))
checks = []
def chk(name, ok, detail=""): checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})

# originals untouched
bad = []
for line in open(STAGE / "original_artifacts_sha256.txt"):
    h, p = line.rstrip("\n").split("  ", 1)
    if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h: bad.append(p)
chk("all original stage-1 artifacts unchanged (sha256 vs start-of-stage record)", not bad, bad[:5])
cfg_hash = {l.split("  ")[1].strip(): l.split("  ")[0] for l in open(STAGE / "logs/config_freeze.sha256")}
chk("stage-2 config and protocol unchanged since freeze", all(hashlib.sha256((STAGE / p).read_bytes()).hexdigest() == h for p, h in cfg_hash.items()))
man = L(ROOT / "results/main/frozen_prompt_manifest.json")["conditions"]
chk("frozen manifest hash == recorded", hashlib.sha256((ROOT / "results/main/frozen_prompt_manifest.json").read_bytes()).hexdigest() == (ROOT / "results/main/frozen_prompt_manifest.sha256").read_text().strip())
bias = L(out / "calibration_bias.json"); EPS, STR = bias["epsilon"], bias["strength"]
chk("calibration constants are the frozen ones", EPS == 1e-8 and STR == 1.0)
cond2p = {c: pid for pid, b in bias["prompts"].items() for c in b["conditions"]}
chk("every condition mapped to exactly one prompt bias", set(cond2p) == set(man) and sum(len(b["conditions"]) for b in bias["prompts"].values()) == len(man))
chk("identical (instruction, demos) share one bias; different prompts have separate entries",
    len({(b["instruction_text"], tuple(b["demo_ids"])) for b in bias["prompts"].values()}) == len(bias["prompts"]))
# q recomputation
def sm(v): m = max(v); e = [math.exp(x - m) for x in v]; s = sum(e); return [x / s for x in e]
for pid, b in bias["prompts"].items():
    probs = [sm(r) for r in b["content_free_log_likelihoods"]]; q = [sum(p[k] for p in probs) / len(probs) for k in range(3)]
    chk(f"{pid}: q == mean of softmax(content-free log-likelihoods); finite; sums to 1", max(abs(a - c) for a, c in zip(q, b["q"])) < 1e-12 and abs(sum(q) - 1) < 1e-12 and all(math.isfinite(x) and x > 0 for x in q))
    chk(f"{pid}: content-free inputs are the frozen list", b["content_free_inputs"] == ["N/A", "[MASK]", ""])
gold = {"source_test": {r["id"]: int(r["label"]) for r in rd(ROOT / "data/source_test.csv")}, "target": {r["id"]: int(r["label"]) for r in rd(ROOT / "data/target_financial_phrasebank.csv")}}
def metrics(y, p):
    cm = [[0] * 3 for _ in range(3)]
    for a, b in zip(y, p): cm[a][b] += 1
    f1 = []
    for k in range(3):
        tp = cm[k][k]; pp = sum(cm[i][k] for i in range(3)); rr = sum(cm[k]); pr = tp / pp if pp else 0; rc = tp / rr if rr else 0; f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    n = sum(map(sum, cm)); return {"accuracy": sum(cm[i][i] for i in range(3)) / n, "macro_f1": sum(f1) / 3, "cm": cm}
recomputed = {}
for cond in man:
    q = bias["prompts"][cond2p[cond]]["q"]
    for d, g in gold.items():
        o = {r["id"]: r for r in rd(ROOT / f"results/main/predictions/{cond}__{d}.csv")}; rows = rd(out / f"predictions/{cond}__{d}.csv"); ids = [r["id"] for r in rows]
        chk(f"{cond}/{d}: ids unique, complete, identical to evaluation membership", len(ids) == len(set(ids)) == len(g) and set(ids) == set(g), len(ids))
        ok_u = ok_c = ok_cal_in_orig = True; pu, pc = [], []
        for r in rows:
            lp = [float(r["lp_negative"]), float(r["lp_neutral"]), float(r["lp_positive"])]
            ok_cal_in_orig &= all(abs(lp[k] - float(o[r["id"]][["lp_negative", "lp_neutral", "lp_positive"][k]])) == 0 for k in range(3))
            cal = [lp[k] - STR * math.log(max(q[k], EPS)) for k in range(3)]; pcal = max(range(3), key=lambda k: (cal[k], -k)); punc = max(range(3), key=lambda k: (lp[k], -k))
            ok_u &= (int(r["pred_uncalibrated"]) == int(o[r["id"]]["pred"]) == punc); ok_c &= (int(r["pred_calibrated"]) == pcal)
            pu.append(int(r["pred_uncalibrated"])); pc.append(int(r["pred_calibrated"]))
        chk(f"{cond}/{d}: saved scores identical to stage-1 scores; uncalibrated pred == stage-1 pred == argmax", ok_u and ok_cal_in_orig)
        chk(f"{cond}/{d}: calibrated pred == argmax(lp - log max(q,1e-8)) recomputed independently (lowest-index ties)", ok_c)
        y = [g[i] for i in ids]; recomputed[f"{cond}__{d}"] = {"uncalibrated": metrics(y, pu), "calibrated": metrics(y, pc)}
chk("source-test support is 300/300/300", all(sum(1 for v in gold["source_test"].values() if v == k) == 300 for k in range(3)))
if (out / "summary_stage2.json").exists():
    S = L(out / "summary_stage2.json")["per_condition"]; worst = 0
    for k, v in recomputed.items():
        for m in ("uncalibrated", "calibrated"):
            worst = max(worst, abs(v[m]["accuracy"] - S[k][m]["accuracy"]), abs(v[m]["macro_f1"] - S[k][m]["macro_f1"]))
            chk(f"{k}/{m}: reported confusion matrix == recomputed", S[k][m]["confusion"] == v[m]["cm"])
    chk("reported accuracy/macro-F1 equal independent recomputation (|diff|<1e-12)", worst < 1e-12, worst)
if (out / "reproduction_check.json").exists():
    A = L(out / "reproduction_check.json"); chk("reuse audit present for all 8 unique prompts x 2 datasets", len(A) == 2 * len(bias["prompts"]), len(A))
    chk("audit: no uncalibrated prediction flips vs stage 1 and max |Δlog-prob| <= 5e-5 (stage-1 tolerance)", all(v["uncalibrated_prediction_flips_vs_original"] == 0 and v["max_abs_diff_logprob"] <= 5e-5 for v in A.values()),
        max(v["max_abs_diff_logprob"] for v in A.values()))
ok = all(c["pass"] for c in checks)
json.dump({"all_pass": ok, "n_checks": len(checks), "checks": checks}, open(out / "verification_stage2.json", "w"), indent=1)
with open(out / "verification_stage2.md", "w") as f:
    f.write(f"# Stage-2 verification\n\nAll checks pass: **{ok}** ({len(checks)} checks)\n\n" + "\n".join(f"- [{'x' if c['pass'] else ' '}] {c['check']} {c['detail'] if not c['pass'] else ''}" for c in checks) + "\n")
print("ALL PASS" if ok else "FAILURES", len(checks)); [print("FAIL:", c) for c in checks if not c["pass"]]
sys.exit(0 if ok else 1)
