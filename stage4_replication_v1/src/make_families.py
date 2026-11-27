"""Stage 4 step 1 (source-only; NO scoring): draw 12 independent instruction families with the stage-1 proposal process (fresh seeds), attach v0/v3/v6 prompts.
Reads ONLY data/source_pool.csv (+ stage-1 instruction texts for the exclusion list). Refuses to overwrite a frozen prompt manifest."""
import hashlib, json, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, yaml
from common import load_yaml
from instructions import Proposer, STYLE_HINTS          # stage-1 code, read-only import
from demos import random_sets
from scoring import Scorer

cfg = yaml.safe_load(open(STAGE / "configs/replication.yaml")); fc = cfg["families"]; ic = load_yaml("configs/experiment.yaml")["instructions"]


def main():
    frozen = STAGE / "logs/prompts_frozen.sha256"
    if frozen.exists(): raise SystemExit("REFUSED: prompt manifest already frozen")
    pool = pd.read_csv(ROOT / cfg["data"]["pool"]); existing = [p["text"] for p in json.load(open(ROOT / "results/main/instructions/instruction_pool.json"))["instructions"]]
    sc = Scorer(str(STAGE / "cache_gen")); P = Proposer(sc, ic); fams, log = [], []
    for att in range(fc["max_attempts"]):
        if len(fams) >= fc["accept_first_valid"]: break
        rng = np.random.default_rng(np.random.SeedSequence([fc["proposal_seed"], att]))
        ex = pd.concat([pool[pool.label == k].iloc[rng.choice(300, ic["n_proposal_examples_per_class"], replace=False)] for k in range(3)]).sample(frac=1, random_state=att)
        shown = "\n".join(f'Text: {" ".join(t.split())}\nLabel: {l}' for t, l in zip(ex.text, ex.label_name)); hint = STYLE_HINTS[att % len(STYLE_HINTS)]
        prompt = (f"Here are labeled examples of short texts:\n\n{shown}\n\nWrite one instruction (one to three sentences) telling a language model "
                  f"how to label the sentiment of a new short text as negative, neutral, or positive. {hint} Output only the instruction.")      # identical to stage 1
        raw = P.generate(prompt, fc["proposal_seed"] * 1000 + att); text = P.clean(raw); bad = P.validate(text, existing + [f["instruction_text"] for f in fams])
        log.append({"attempt": att, "example_ids": ex.id.tolist(), "style_hint": hint, "raw": raw, "cleaned": text, "rejected": bad})
        if not bad: fams.append({"family": f"F{len(fams):02d}", "attempt": att, "instruction_text": text})
    assert len(fams) == fc["accept_first_valid"], f"only {len(fams)} valid families in {fc['max_attempts']} attempts"
    prompts = []
    for i, f in enumerate(fams):
        rs = random_sets(pool, 10000 + i, [3, 6], 1)
        for variant, n in (("v0", 0), ("v3", 3), ("v6", 6)):
            idx = rs[n][0] if n else []; demos = [(pool.text.iloc[j], pool.label_name.iloc[j]) for j in idx]
            h = hashlib.sha256(json.dumps([f["instruction_text"], [list(d) for d in demos]], ensure_ascii=False).encode()).hexdigest()
            prompts.append({"prompt_id": f"{f['family']}_{variant}", "family": f["family"], "variant": variant, "instruction_text": f["instruction_text"], "demos": demos,
                            "demo_ids": pool.id.iloc[idx].tolist() if n else [], "prompt_hash": h})
    (STAGE / "results").mkdir(exist_ok=True)
    with open(STAGE / "results/family_generation_log.jsonl", "w") as fh:
        for r in log: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"families": fams, "n_attempts": len(log), "n_rejected": sum(1 for r in log if r["rejected"]), "rejection_reasons": {k: sum(1 for r in log if r["rejected"] == k) for k in {r["rejected"] for r in log if r["rejected"]}},
               "generation": {"calls": P.calls, "seconds": P.gen_seconds, "new_tokens": P.gen_tokens}}, open(STAGE / "results/families.json", "w"), indent=1, ensure_ascii=False)
    pj = STAGE / "results/prompts_full.json"; json.dump(prompts, open(pj, "w"), indent=1, ensure_ascii=False)
    frozen.write_text(hashlib.sha256(pj.read_bytes()).hexdigest() + "  results/prompts_full.json\n")
    md = ["# Families (instruction texts) and prompts (36)\n", "| family | attempt | instruction |\n|---|---|---|"] + [f"| {f['family']} | {f['attempt']} | {f['instruction_text']} |" for f in fams]
    md += ["", "| prompt | family | variant | demos | prompt sha256 (16) |\n|---|---|---|---|---|"] + [f"| {p['prompt_id']} | {p['family']} | {p['variant']} | {len(p['demo_ids'])} | {p['prompt_hash'][:16]} |" for p in prompts]
    (STAGE / "results/families_manifest.md").write_text("\n".join(md) + "\n"); print("\n".join(md[:16])); print("attempts", len(log), "rejected", sum(1 for r in log if r["rejected"]))


if __name__ == "__main__":
    main()
