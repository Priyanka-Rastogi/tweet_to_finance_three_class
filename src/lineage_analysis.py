"""Uses ONLY saved search/instruction/metric files (no new scoring): candidate lineage, matched-slot D-vs-E comparison on the
selection set, and source-selection vs final-test scores."""
import json, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results/main"; L = lambda p: json.load(open(R / p))
ip = L("instructions/instruction_pool.json"); I = {p["id"]: p for p in ip["instructions"]}
rs, sel0 = L("instructions/refine_scores.json"), L("instructions/selection_scores_no_demo.json")
md = ["# Lineage and selection analysis (derived from saved files only)\n", "## Candidate lineage (zero-demo scores; refinement set → selection set)\n",
      "| id | origin | prompt tokens | refine macro-F1 | selection macro-F1 (no demos) |\n|---|---|---|---|---|"]
for i, p in I.items(): md.append(f"| {i} | {p['origin']} | {p['prompt_tokens']} | {rs[i]['macro_f1']:.3f} | {sel0[i]['macro_f1']:.3f} |")
md.append("\nI04 (best zero-demo, = B) is an **initial proposal**. The only error-guided revisions are I06 and I07 (round 1, parent I04); neither beat its parent with zero demonstrations on either set. Round 2 never ran (gain < 0.005).\n")
# matched slots
md.append("## D vs E on matched slots (selection set; same instruction/size/set-index, only demo source differs)\n\n| seed | mean sel-F1 random (59 slots) | mean sel-F1 diverse | E>D slots | D>E slots | ties | best D | best E |\n|---|---|---|---|---|---|---|---|")
by_inst = {i: {"D": [], "E": []} for i in I}; by_size = {3: {"D": [], "E": []}, 6: {"D": [], "E": []}}
for s in (0, 1, 2):
    D, E = L(f"search/D_random_seed{s}.json"), L(f"search/E_diverse_seed{s}.json"); d = D["configs"][1:]; e = E["configs"][1:]
    df = np.array([x["metrics"]["macro_f1"] for x in d]); ef = np.array([x["metrics"]["macro_f1"] for x in e])
    for x, y in zip(d, e):
        by_inst[x["instruction_id"]]["D"].append(x["metrics"]["macro_f1"]); by_inst[x["instruction_id"]]["E"].append(y["metrics"]["macro_f1"])
        by_size[x["size"]]["D"].append(x["metrics"]["macro_f1"]); by_size[x["size"]]["E"].append(y["metrics"]["macro_f1"])
    bd = max(D["configs"], key=lambda c: c["metrics"]["macro_f1"]); be = max(E["configs"], key=lambda c: c["metrics"]["macro_f1"])
    md.append(f"| {s} | {df.mean():.3f} | {ef.mean():.3f} | {(ef>df).sum()} | {(df>ef).sum()} | {(ef==df).sum()} | {bd['config_id']} {bd['instruction_id']}/{bd['size']} {bd['metrics']['macro_f1']:.3f} | {be['config_id']} {be['instruction_id']}/{be['size']} {be['metrics']['macro_f1']:.3f} |")
md.append("\n## Mean selection macro-F1 of evaluated *with-demonstration* configurations, pooled over seeds\n\n| group | random | diverse | n configs each |\n|---|---|---|---|")
for i, v in by_inst.items(): md.append(f"| instruction {i} ({I[i]['origin']}) | {np.mean(v['D']):.3f} | {np.mean(v['E']):.3f} | {len(v['D'])} |")
for n, v in by_size.items(): md.append(f"| {n} demonstrations | {np.mean(v['D']):.3f} | {np.mean(v['E']):.3f} | {len(v['D'])} |")
md.append("\nSelection-set scores are from the 300-example selection set; they are *not* test scores.\n")
# selection vs final
man = L("frozen_prompt_manifest.json")["conditions"]; md.append("## Source-selection score vs final scores (macro-F1)\n\n| run | prompt | selection (300, source) | source test (900, source) | target (2259) |\n|---|---|---|---|---|")
M = lambda r, d: L(f"metrics/{r}__{d}.json")["macro_f1"]
for k, v in man.items():
    if k in ("A", "B", "C_seed0", "C_seed1", "C_seed2") or k[0] in "DE":
        s = v.get("selection_macro_f1", sel0.get(v["instruction_id"], {}).get("macro_f1") if v["size"] == 0 else float("nan"))
        md.append(f"| {k} | {v['instruction_id']} + {v['size']} demos | {s:.3f} | {M(k,'source_test'):.3f} | {M(k,'target'):.3f} |")
(R / "lineage_analysis.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
