"""Stage 2: for each seed, build demo candidates, run matched D (random) / E (diverse) prompt-configuration searches on the
selection set, run condition C, then FREEZE the prompt manifest. No target data and no test data are touched here."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, LABELS, load_yaml, save_json, load_json
from scoring import Scorer, macro_metrics
from demos import random_sets, diverse_sets
from instructions import rank_key


def evaluate(sc, instr, demos, df):
    r = sc.score(instr, demos, list(zip(df.id, df.text))); pred = [sc.predict(r[i]) for i in df.id]
    return macro_metrics(df.label.values, pred)


def main(a):
    cfg = load_yaml(a.config); res = ROOT / (a.results_dir or cfg["results_dir"]); sc = Scorer(a.cache or cfg["cache"])
    pool = pd.read_csv(ROOT / "data/source_pool.csv"); ref = pd.read_csv(ROOT / "data/source_refine.csv"); sel = pd.read_csv(ROOT / "data/source_select.csv")
    if a.smoke: sel = sel.groupby("label").head(10)
    ip = load_json(res / "instructions/instruction_pool.json"); I = ip["instructions"]; by_id = {p["id"]: p for p in I}; B = ip["B_id"]
    dc, sz = cfg["demos"], cfg["demos"]["sizes"]; cap = cfg["search"]["max_configs_per_seed_per_optimizer"]
    # refinement-set errors of the instruction that was best on the refinement set (source-only; used for diverse-set slots)
    rm = {p["id"]: evaluate(sc, p["text"], [], ref) for p in I}
    rbest = min(rm, key=lambda i: rank_key(rm[i], by_id[i]["prompt_tokens"], i))
    r = sc.score(by_id[rbest]["text"], [], list(zip(ref.id, ref.text))); pr = np.array([sc.predict(r[i]) for i in ref.id])
    wrong = ref[pr != ref.label.values]; errs = {k: wrong[wrong.label == k].text.tolist() for k in range(3)}
    to_demo = lambda idxs: [(pool.text.iloc[i], pool.label_name.iloc[i]) for i in idxs]
    manifest = {"conditions": {}, "instruction_pool_ids": [p["id"] for p in I], "B_id": B, "refine_best_id_for_error_slots": rbest}
    costs = {"seeds": {}}; (res / "search").mkdir(parents=True, exist_ok=True)
    for seed in cfg["seeds"]:
        rs = random_sets(pool, seed, sz, dc["sets_per_size"])
        t0 = time.time(); ds, dcost = diverse_sets(pool, seed, sz, dc["sets_per_size"], dc["tfidf"], errs); dcost["total_seconds_incl_selection"] = time.time() - t0
        # ---- matched slot assignment: B zero-demo + (cap-1) slots; every instruction represented ----
        rng = np.random.default_rng(1000 + seed); n_i = len(I); slots_total = cap - 1; base, extra = divmod(slots_total, n_i)
        extra_ids = set(rng.choice(n_i, extra, replace=False).tolist()); allslots = [(n, j) for n in sz for j in range(dc["sets_per_size"])]
        slots = []
        for ii, p in enumerate(I):
            k = base + (1 if ii in extra_ids else 0)
            for s in rng.choice(len(allslots), k, replace=False): slots.append((p["id"], *allslots[s]))
        assert len(slots) == slots_total and {s[0] for s in slots} == {p["id"] for p in I}
        for name, sets in [("D_random", rs), ("E_diverse", ds)]:
            sc.stats.update({k: 0 if not isinstance(v, float) else 0.0 for k, v in sc.stats.items()}); t0 = time.time()
            cfgs = [{"config_id": "cfg00", "instruction_id": B, "size": 0, "set_index": None, "demo_ids": []}]
            for n_, (iid, size, j) in enumerate(slots, 1):
                cfgs.append({"config_id": f"cfg{n_:02d}", "instruction_id": iid, "size": size, "set_index": j, "demo_ids": pool.id.iloc[sets[size][j]].tolist()})
            assert len(cfgs) == cap
            for c in cfgs:
                dm = to_demo(sets[c["size"]][c["set_index"]]) if c["size"] else []
                c["prompt_tokens"] = sc.prompt_tokens(by_id[c["instruction_id"]]["text"], dm)
                c["metrics"] = evaluate(sc, by_id[c["instruction_id"]]["text"], dm, sel)
            best = min(cfgs, key=lambda c: rank_key(c["metrics"], c["prompt_tokens"], c["config_id"]))
            st = dict(sc.stats); st["wall_seconds"] = time.time() - t0
            save_json({"seed": seed, "optimizer": name, "cap": cap, "configs": cfgs, "selected": best["config_id"], "cost": st},
                      res / f"search/{name}_seed{seed}.json")
            manifest["conditions"][f"{name[0]}_seed{seed}"] = {"instruction_id": best["instruction_id"], "size": best["size"], "demo_ids": best["demo_ids"],
                                                                "config_id": best["config_id"], "selection_macro_f1": best["metrics"]["macro_f1"]}
            costs["seeds"][f"{name}_seed{seed}"] = st
            print(seed, name, "selected", best["config_id"], best["instruction_id"], "size", best["size"], f'selF1 {best["metrics"]["macro_f1"]:.3f}', f'tokens {st["nominal_tokens"]} actual_fwd {st["forward_examples"]}')
        costs["seeds"][f"diversity_preprocessing_seed{seed}"] = dcost
        # ---- C: fixed baseline instruction + first random balanced six-set (no selection) ----
        manifest["conditions"][f"C_seed{seed}"] = {"instruction_id": "I00", "size": 6, "demo_ids": pool.id.iloc[rs[6][0]].tolist(), "config_id": "random6_set0"}
        save_json({"random": {n: [pool.id.iloc[s].tolist() for s in rs[n]] for n in sz}, "diverse": {n: [pool.id.iloc[s].tolist() for s in ds[n]] for n in sz},
                   "slots": slots}, res / f"search/demo_candidates_seed{seed}.json")
    manifest["conditions"]["A"] = {"instruction_id": "I00", "size": 0, "demo_ids": []}
    manifest["conditions"]["B"] = {"instruction_id": B, "size": 0, "demo_ids": []}
    for k, v in manifest["conditions"].items():
        v["instruction_text"] = by_id[v["instruction_id"]]["text"]
        v["demos"] = [{"id": i, "text": pool.set_index("id").text[i], "label_name": pool.set_index("id").label_name[i]} for i in v["demo_ids"]]
    costs["torch_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    save_json(costs, res / "search/search_costs.json"); save_json(manifest, res / "frozen_prompt_manifest.json")
    import hashlib; h = hashlib.sha256((res / "frozen_prompt_manifest.json").read_bytes()).hexdigest()
    (res / "frozen_prompt_manifest.sha256").write_text(h + "\n"); print("FROZEN manifest sha256", h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/experiment.yaml"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache"); ap.add_argument("--results_dir"); main(ap.parse_args())
