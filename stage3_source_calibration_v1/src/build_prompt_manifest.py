"""Map every stage-1 condition and seed to the exact prompt hash; reconcile 11 conditions with distinct prompts; record sharing structure."""
import hashlib, itertools, json, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
import yaml
cfg = yaml.safe_load(open(STAGE / "configs/calibration_stage3.yaml"))
man_path = ROOT / cfg["frozen_inputs"]["stage1_manifest"]
assert hashlib.sha256(man_path.read_bytes()).hexdigest() == cfg["frozen_inputs"]["stage1_manifest_sha256"] == (ROOT / "results/main/frozen_prompt_manifest.sha256").read_text().strip()
man = json.load(open(man_path))["conditions"]
phash = lambda v: hashlib.sha256(json.dumps([v["instruction_text"], [[d["text"], d["label_name"]] for d in v["demos"]]], ensure_ascii=False).encode()).hexdigest()
prompts, rows = {}, []
for cond, v in man.items():
    h = phash(v)
    if h not in prompts:
        prompts[h] = {"prompt_id": f"P{len(prompts):02d}", "prompt_hash": h, "instruction_id": v["instruction_id"], "instruction_text": v["instruction_text"], "demo_ids": v["demo_ids"],
                      "demos": [(d["text"], d["label_name"]) for d in v["demos"]], "conditions": []}
    prompts[h]["conditions"].append(cond)
    rows.append({"condition": cond, "seed": (int(cond.split("seed")[1]) if "seed" in cond else None), "prompt_id": prompts[h]["prompt_id"], "prompt_hash": h,
                 "instruction_id": v["instruction_id"], "n_demos": len(v["demo_ids"]), "demo_ids": v["demo_ids"]})
P = list(prompts.values()); fam = {}
for p in P: fam.setdefault(p["instruction_id"], []).append(p["prompt_id"])
shared = {f"{a['prompt_id']}~{b['prompt_id']}": sorted(set(a["demo_ids"]) & set(b["demo_ids"])) for a, b in itertools.combinations(P, 2) if set(a["demo_ids"]) & set(b["demo_ids"])}
out = {"n_conditions": len(man), "n_distinct_prompts": len(P), "reconciliation": "11 conditions/runs map to 8 distinct prompts; B = D_seed1 = D_seed2 = E_seed1",
       "condition_to_prompt": rows, "prompts": [{k: v for k, v in p.items() if k != "demos"} for p in P], "instruction_families": fam, "shared_demonstration_ids_between_prompts": shared,
       "independence_note": "Distinct prompts are NOT independent evidence units: shared instruction text, overlapping demonstrations, one model, one proposal seed, one dataset pair."}
assert len(man) == 11 and len(P) == 8 and len(prompts[phash(man["B"])]["conditions"]) == 4
(STAGE / "results").mkdir(exist_ok=True); json.dump(out, open(STAGE / "results/prompt_manifest_stage3.json", "w"), indent=1, ensure_ascii=False)
json.dump([{**{k: v for k, v in p.items()}} for p in P], open(STAGE / "results/prompts_full.json", "w"), indent=1, ensure_ascii=False)
md = ["# Condition → prompt mapping (11 conditions, 8 distinct prompts)\n", "| condition | prompt id | instruction | #demos | prompt sha256 (first 16) |\n|---|---|---|---|---|"]
md += [f"| {r['condition']} | {r['prompt_id']} | {r['instruction_id']} | {r['n_demos']} | {r['prompt_hash'][:16]} |" for r in rows]
md += ["", f"Instruction families: {fam}", f"Shared demonstration ids between prompts: {shared}", "", out["independence_note"]]
(STAGE / "results/prompt_manifest_stage3.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
