"""Independent recomputation: does NOT import scoring.py. Re-derives predictions from saved log-probs and all metrics from
prediction CSVs joined to the data CSVs by stable id; checks completeness and the freeze."""
import csv, hashlib, json, sys, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
LAB = ["negative", "neutral", "positive"]


def read(p):
    with open(p, encoding="utf-8", newline="") as f: return list(csv.DictReader(f))


def metrics(gold, pred):
    cm = [[0] * 3 for _ in range(3)]
    for g, p in zip(gold, pred): cm[g][p] += 1
    n = sum(map(sum, cm)); out = {"accuracy": sum(cm[i][i] for i in range(3)) / n, "confusion": cm, "precision": [], "recall": [], "f1": [], "support": [sum(r) for r in cm]}
    for k in range(3):
        tp = cm[k][k]; pp = sum(cm[i][k] for i in range(3)); rr = sum(cm[k])
        p = tp / pp if pp else 0.0; r = tp / rr if rr else 0.0
        out["precision"].append(p); out["recall"].append(r); out["f1"].append(2 * p * r / (p + r) if p + r else 0.0)
    out["macro_f1"] = sum(out["f1"]) / 3; return out


def main(res_dir, smoke=False):
    res = ROOT / res_dir; rep = {"checks": [], "max_abs_metric_diff": 0.0}; ok = True
    def chk(name, cond, detail=""):
        nonlocal ok; ok &= bool(cond); rep["checks"].append({"check": name, "pass": bool(cond), "detail": detail})
    h = hashlib.sha256((res / "frozen_prompt_manifest.json").read_bytes()).hexdigest()
    chk("frozen manifest hash matches recorded hash", h == (res / "frozen_prompt_manifest.sha256").read_text().strip())
    man = json.load(open(res / "frozen_prompt_manifest.json"))
    gold = {"source_test": {r["id"]: int(r["label"]) for r in read(ROOT / "data/source_test.csv")},
            "target": {r["id"]: int(r["label"]) for r in read(ROOT / "data/target_financial_phrasebank.csv")}}
    if smoke:
        keep = {d: {r["id"] for r in read(ROOT / f)} for d, f in [("source_test", "data/source_test.csv"), ("target", "data/target_financial_phrasebank.csv")]}
        for d in gold:
            seen = {0: 0, 1: 0, 2: 0}; ids = []
            for r in read(ROOT / ("data/source_test.csv" if d == "source_test" else "data/target_financial_phrasebank.csv")):
                if seen[int(r["label"])] < 10: seen[int(r["label"])] += 1; ids.append(r["id"])
            gold[d] = {i: gold[d][i] for i in ids}
    pool_ids = {r["id"] for r in read(ROOT / "data/source_pool.csv")}
    chk("all demonstration ids are source-pool ids", all(set(v["demo_ids"]) <= pool_ids for v in man["conditions"].values()))
    chk("demos disjoint from test/target ids", all(not (set(v["demo_ids"]) & (set(gold["source_test"]) | set(gold["target"]))) for v in man["conditions"].values()))
    for cond in man["conditions"]:
        for d, g in gold.items():
            rows = read(res / f"predictions/{cond}__{d}.csv"); ids = [r["id"] for r in rows]
            chk(f"{cond}/{d}: ids unique, complete, none extra", len(ids) == len(set(ids)) == len(g) and set(ids) == set(g), f"{len(ids)} vs {len(g)}")
            pred = []; tie_ok = True
            for r in rows:
                lp = [float(r["lp_negative"]), float(r["lp_neutral"]), float(r["lp_positive"])]
                p = max(range(3), key=lambda k: (lp[k], -k)); tie_ok &= (p == int(r["pred"])); pred.append(int(r["pred"]))
            chk(f"{cond}/{d}: saved pred == argmax(saved log-probs) with lowest-index tie rule", tie_ok)
            m = metrics([g[r["id"]] for r in rows], pred); sv = json.load(open(res / f"metrics/{cond}__{d}.json"))
            diff = max(abs(m["accuracy"] - sv["accuracy"]), abs(m["macro_f1"] - sv["macro_f1"]),
                       *[abs(a - b) for k in ("precision", "recall", "f1") for a, b in zip(m[k], sv[k])])
            rep["max_abs_metric_diff"] = max(rep["max_abs_metric_diff"], diff)
            chk(f"{cond}/{d}: recomputed metrics/confusion/support equal saved", diff < 1e-9 and m["confusion"] == sv["confusion"] and m["support"] == sv["support"])
            if d == "source_test" and not smoke: chk(f"{cond}/{d}: source test is class-balanced (support 300 each)", m["support"] == [300] * 3)
    rep["all_pass"] = ok; json.dump(rep, open(res / "verification_report.json", "w"), indent=1)
    with open(res / "verification_report.md", "w") as f:
        f.write(f"# Verification report\n\nAll checks pass: **{ok}** ({len(rep['checks'])} checks). Max |recomputed - saved| metric difference: {rep['max_abs_metric_diff']:.2e}\n\n")
        for c in rep["checks"]: f.write(f"- [{'x' if c['pass'] else ' '}] {c['check']} {c['detail']}\n")
    print("ALL PASS" if ok else "FAILURES", len(rep["checks"]), "checks; max diff", rep["max_abs_metric_diff"]); return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results_dir", default="results/main"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); sys.exit(main(a.results_dir, a.smoke))
