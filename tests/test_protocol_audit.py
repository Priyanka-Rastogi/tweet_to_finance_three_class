"""Post-hoc audit of saved search artifacts against the frozen protocol (reads results/main; skips seeds not yet finished)."""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import pandas as pd, pytest
from common import ROOT, load_yaml
from instructions import rank_key

R = ROOT / "results/main"; CFG = load_yaml("configs/experiment.yaml")
pool = pd.read_csv(ROOT / "data/source_pool.csv"); pool_ids = set(pool.id)
ref_ids = set(pd.read_csv(ROOT / "data/source_refine.csv").id)
bad_ids = set(pd.read_csv(ROOT / "data/source_test.csv").id) | set(pd.read_csv(ROOT / "data/target_financial_phrasebank.csv").id) | set(pd.read_csv(ROOT / "data/source_select.csv").id)
IP = json.load(open(R / "instructions/instruction_pool.json")); INS = IP["instructions"]
seeds_done = [s for s in CFG["seeds"] if (R / f"search/D_random_seed{s}.json").exists() and (R / f"search/E_diverse_seed{s}.json").exists()]


def test_instruction_pool_limits_and_lineage():
    assert len(INS) <= 10 and len({p["text"].lower() for p in INS}) == len(INS)
    assert max(p["round"] for p in INS) <= 2 and INS[0]["id"] == "I00" and INS[0]["origin"] == "baseline"
    assert sum(1 for p in INS if p["round"] == 0) - 1 <= 5
    banned = set(CFG["instructions"]["banned_words"])
    for p in INS: assert not (set(re.findall(r"[a-z']+", p["text"].lower())) & banned), p


def test_proposals_use_source_only_and_separate_sets():
    for line in open(R / "instructions/proposal_log.jsonl"):
        r = json.loads(line)
        ids = set(r.get("example_ids", [])) | {i for c in r.get("error_categories", []) for i in c["example_ids"]}
        if r["stage"] == "initial": assert ids <= pool_ids
        if r["stage"].startswith("refine_round"): assert ids <= ref_ids and not (ids & bad_ids - ref_ids)
        assert not (ids & (bad_ids - ref_ids))
        if "prompt" in r: assert not (set(re.findall(r"[a-z']+", r["prompt"].lower())) & {"finance", "financial", "stock", "investor"})
    assert len(set(pd.read_csv(ROOT / "data/source_refine.csv").id) & set(pd.read_csv(ROOT / "data/source_select.csv").id)) == 0


@pytest.mark.parametrize("seed", seeds_done or [pytest.param(0, marks=pytest.mark.skip("search not finished"))])
def test_search_protocol(seed):
    cap = CFG["search"]["max_configs_per_seed_per_optimizer"]; D = json.load(open(R / f"search/D_random_seed{seed}.json")); E = json.load(open(R / f"search/E_diverse_seed{seed}.json"))
    cand = json.load(open(R / f"search/demo_candidates_seed{seed}.json")); ids = {p["id"] for p in INS}
    for S in (D, E):
        c = S["configs"]; assert len(c) == cap and len({x["config_id"] for x in c}) == cap
        assert {x["instruction_id"] for x in c} == ids                                  # every instruction represented
        z = c[0]; assert z["size"] == 0 and z["demo_ids"] == [] and z["instruction_id"] == IP["B_id"]   # zero-demo fallback = B
        for x in c:
            if x["size"]:
                lab = pool.set_index("id").loc[x["demo_ids"], "label"].tolist()
                assert len(x["demo_ids"]) == x["size"] and set(x["demo_ids"]) <= pool_ids and len(set(x["demo_ids"])) == x["size"]
                assert lab == [0, 1, 2] * (x["size"] // 3)                               # balanced, fixed class-interleaved order
        best = min(c, key=lambda x: rank_key(x["metrics"], x["prompt_tokens"], x["config_id"])); assert best["config_id"] == S["selected"]
    assert [(x["instruction_id"], x["size"], x["set_index"]) for x in D["configs"]] == [(x["instruction_id"], x["size"], x["set_index"]) for x in E["configs"]]  # matched
    for kind in ("random", "diverse"):
        for n in ("3", "6"):
            sets = cand[kind][n]; assert len(sets) == 6 <= CFG["demos"]["sets_per_size"]
            assert len({tuple(sorted(s)) for s in sets}) == 6, f"{kind}{n} has duplicate candidate sets"


def test_manifest_if_frozen():
    if not (R / "frozen_prompt_manifest.json").exists(): pytest.skip("not frozen yet")
    m = json.load(open(R / "frozen_prompt_manifest.json"))["conditions"]
    assert set(m) == {"A", "B"} | {f"{c}_seed{s}" for c in "CDE" for s in CFG["seeds"]}
    for k, v in m.items(): assert set(v["demo_ids"]) <= pool_ids
