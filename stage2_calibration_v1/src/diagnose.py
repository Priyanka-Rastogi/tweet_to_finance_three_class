"""Diagnose the ORIGINAL (stage-1) saved predictions. Quantitative parts are deterministic; the qualitative sample is seeded and uses keyword
heuristics (diagnostic only, not annotation). Nothing here feeds into calibration (config frozen; see logs/config_freeze.sha256)."""
import json, re, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, yaml
from metrics import summarize, majority_reference, LABELS
from common import load_json, save_json

cfg = yaml.safe_load(open(STAGE / "configs/calibration.yaml")); orig = ROOT / cfg["original_results_dir"]; out = STAGE / "results/diagnostics"; out.mkdir(parents=True, exist_ok=True)
man = load_json(orig / "frozen_prompt_manifest.json")["conditions"]
DATA = {"source_test": pd.read_csv(ROOT / "data/source_test.csv"), "target": pd.read_csv(ROOT / "data/target_financial_phrasebank.csv")}
pred = lambda c, d: pd.read_csv(orig / f"predictions/{c}__{d}.csv").set_index("id").loc[DATA[d].id].pred.values
same = lambda a, b: (man[a]["instruction_text"], man[a]["demo_ids"]) == (man[b]["instruction_text"], man[b]["demo_ids"])

# ---- 1. per-condition summaries ----
S = {f"{c}__{d}": summarize(DATA[d].label.values, pred(c, d)) for c in man for d in DATA}
save_json(S, out / "per_condition_summary.json")
M = {d: majority_reference(DATA[d].label.values) for d in DATA}; save_json(M, out / "majority_reference.json")
# ---- 2. paired comparisons with improved/harmed ids ----
pairs = [("A", "B")] + [("B", c) for c in ("D_seed0", "E_seed0", "E_seed2")]
rows = []; cmp_summary = {}
for base, new in pairs + [("B", c) for c in ("D_seed1", "D_seed2", "E_seed1")]:
    for d, df in DATA.items():
        y = df.label.values; pb, pn = pred(base, d), pred(new, d); cb, cn = pb == y, pn == y
        imp, harm = df.id[~cb & cn].tolist(), df.id[cb & ~cn].tolist(); chg = int((pb != pn).sum())
        cmp_summary[f"{base}->{new}__{d}"] = {"identical_prompt": same(base, new), "n_changed_predictions": chg, "improved": len(imp), "harmed": len(harm),
                                              "wrong_to_other_wrong": int((~cb & ~cn & (pb != pn)).sum()), "net": len(imp) - len(harm)}
        for i, t in enumerate(df.id):
            if pb[i] != pn[i]: rows.append({"comparison": f"{base}->{new}", "dataset": d, "id": t, "gold": LABELS[y[i]], "pred_base": LABELS[pb[i]], "pred_new": LABELS[pn[i]],
                                            "outcome": "improved" if (not cb[i] and cn[i]) else "harmed" if (cb[i] and not cn[i]) else "wrong_to_other_wrong"})
pd.DataFrame(rows).to_csv(out / "changed_examples_by_comparison.csv", index=False); save_json(cmp_summary, out / "comparison_counts.json")

# ---- 3. qualitative sample (keyword heuristics -> categories; seeded) ----
CATS = {"negation": r"\b(not|no|never|n't|cannot|without|neither|nor|none|fail(?:ed|s)?|lack)\b|n't",
        "mixed_sentiment": r"\b(but|however|although|though|despite|while|yet|whereas)\b",
        "tweet_specific": r"@user|#\w+|https?://|\bRT\b|[\U0001F300-\U0001FAFF]|:\)|:\(|!!+|\blol\b|\bomg\b",
        "financial_terms": r"\b(EUR|USD|mn|million|billion|profit|sales|revenue|operating|quarter|shares|dividend|net)\b"}
rng = np.random.default_rng(cfg["qualitative"]["seed"]); n = cfg["qualitative"]["n_per_cell"]; qrows = []
for c in ("A", "B", "D_seed0"):
    for d, df in DATA.items():
        p = pred(c, d); ok = p == df.label.values
        for cat, rx in CATS.items():
            flag = df.text.str.contains(rx, flags=re.I, regex=True).values
            for status, mask in (("correct", ok), ("incorrect", ~ok)):
                idx = np.where(flag & mask)[0]; pick = rng.choice(idx, min(n, len(idx)), replace=False) if len(idx) else []
                for i in pick: qrows.append({"condition": c, "dataset": d, "category_flag": cat, "status": status, "id": df.id.iloc[i], "gold": LABELS[df.label.iloc[i]], "pred": LABELS[p[i]], "text": df.text.iloc[i]})
        fl = {cat: float(df.text.str.contains(rx, flags=re.I, regex=True).mean()) for cat, rx in CATS.items()}; save_json(fl, out / f"flag_prevalence_{d}.json")
pd.DataFrame(qrows).to_csv(out / "qualitative_sample.csv", index=False)
print("diagnostics written:", len(rows), "changed-example rows,", len(qrows), "qualitative rows")
print(json.dumps(M, indent=1)); print(json.dumps({k: v for k, v in cmp_summary.items()}, indent=0)[:2500])
