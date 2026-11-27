"""Stage 1: baseline + domain-neutral candidate instructions, error-guided refinement (refinement set only),
selection of B on the separate selection set. Proposals use source-train / source-refinement examples only."""
import argparse, json, re, time, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, LABELS, load_yaml, save_json
from scoring import Scorer, macro_metrics

BASELINE = "Classify the sentiment of the text as exactly one of: negative, neutral, positive."
STYLE_HINTS = ["Define each of the three labels briefly.", "Be explicit about when a text should be neutral.",
               "Keep it to one short sentence.", "Mention that the label must be a single word.",
               "Tell the classifier to focus on the writer's attitude rather than on the topic."]


def rank_key(m, ntok, iid):   # selection rule: macro-F1 desc, accuracy desc, fewer prompt tokens, stable id
    return (-round(m["macro_f1"], 12), -round(m["accuracy"], 12), ntok, iid)


class Proposer:
    def __init__(self, sc, cfg):
        self.sc, self.cfg = sc, cfg; self.gen_seconds = 0.0; self.gen_tokens = 0; self.calls = 0

    def generate(self, prompt, seed):
        sc, g = self.sc, self.cfg["gen"]
        ids = sc.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt").to(sc.device)
        torch.manual_seed(seed); t0 = time.time()
        with torch.no_grad():
            out = sc.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=g["temperature"], top_p=g["top_p"],
                                    max_new_tokens=g["max_new_tokens"], pad_token_id=sc.tok.pad_token_id)
        self.gen_seconds += time.time() - t0; self.calls += 1; self.gen_tokens += out.shape[1] - ids.shape[1]
        return sc.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def clean(self, raw):
        t = raw.strip().strip('"').strip()
        t = re.sub(r"^(instruction|improved instruction)\s*:\s*", "", t, flags=re.I).strip().strip('"')
        return " ".join(t.split())

    def validate(self, text, existing):
        words = re.findall(r"[a-z']+", text.lower())
        if not (8 <= len(words) <= 90): return "length"
        if not all(l in words for l in LABELS): return "missing_label_name"
        if set(words) & set(self.cfg["banned_words"]): return "domain_word"
        if "\n" in text or "text:" in text.lower() or "**" in text: return "format"
        if text[-1] not in '.!?"': return "truncated_or_unfinished"
        if text.lower() in {e.lower() for e in existing}: return "duplicate"
        return None


def evaluate(sc, instr, df):
    r = sc.score(instr, [], list(zip(df.id, df.text)))
    pred = [sc.predict(r[i]) for i in df.id]
    return macro_metrics(df.label.values, pred), r, pred


def main(a):
    cfg = load_yaml(a.config); ic = cfg["instructions"]
    out = ROOT / (a.results_dir or cfg["results_dir"]) / "instructions"; out.mkdir(parents=True, exist_ok=True)
    sc = Scorer(a.cache or cfg["cache"]); P = Proposer(sc, ic)
    pool, ref, sel = [pd.read_csv(ROOT / f"data/source_{n}.csv") for n in ["pool", "refine", "select"]]
    if a.smoke:
        ref, sel = ref.groupby("label").head(10), sel.groupby("label").head(10)
    log = open(out / "proposal_log.jsonl", "w")
    def L(**k): log.write(json.dumps(k, ensure_ascii=False) + "\n"); log.flush()

    pool_instr = [{"id": "I00", "text": BASELINE, "origin": "baseline", "round": 0}]
    # ---- initial proposals: source-train examples only ----
    rng = np.random.default_rng(ic["proposal_seed"]); n_ex = ic["n_proposal_examples_per_class"]
    for att in range(ic["max_attempts"]):
        if len(pool_instr) - 1 >= ic["n_initial_max"]: break
        ex = pd.concat([pool[pool.label == k].iloc[rng.choice(300, n_ex, replace=False)] for k in range(3)]).sample(frac=1, random_state=att)
        shown = "\n".join(f'Text: {" ".join(t.split())}\nLabel: {l}' for t, l in zip(ex.text, ex.label_name))
        hint = STYLE_HINTS[att % len(STYLE_HINTS)]
        prompt = (f"Here are labeled examples of short texts:\n\n{shown}\n\nWrite one instruction (one to three sentences) telling a language model "
                  f"how to label the sentiment of a new short text as negative, neutral, or positive. {hint} Output only the instruction.")
        raw = P.generate(prompt, ic["proposal_seed"] * 1000 + att); text = P.clean(raw)
        bad = P.validate(text, [p["text"] for p in pool_instr])
        L(stage="initial", attempt=att, example_ids=ex.id.tolist(), prompt=prompt, raw=raw, cleaned=text, rejected=bad)
        if not bad:
            pool_instr.append({"id": f"I{len(pool_instr):02d}", "text": text, "origin": f"initial_attempt_{att}", "round": 0})
    gen_cost_initial = {"calls": P.calls, "seconds": P.gen_seconds, "new_tokens": P.gen_tokens}

    # ---- refinement set scoring + error-guided revisions (refinement-set errors only) ----
    refine_scores, stops = {}, []
    def score_new():
        for p in pool_instr:
            if p["id"] not in refine_scores:
                m, r, pred = evaluate(sc, p["text"], ref); refine_scores[p["id"]] = {"metrics": m, "pred": pred, "lp": r}
    def best(scores):
        tok = {p["id"]: sc.prompt_tokens(p["text"], []) for p in pool_instr}
        return min(scores, key=lambda i: rank_key(scores[i]["metrics"], tok[i], i))
    score_new(); cur_best = best(refine_scores)
    L(stage="refine_round0", scores={i: (s["metrics"]["macro_f1"], s["metrics"]["accuracy"]) for i, s in refine_scores.items()}, best=cur_best)
    for rnd in range(1, ic["refine_rounds_max"] + 1):
        if len(pool_instr) >= ic["total_max"]:
            stops.append({"round": rnd, "decision": "stop", "reason": "total_max reached"}); break
        b = next(p for p in pool_instr if p["id"] == cur_best); s = refine_scores[cur_best]
        cm = np.array(s["metrics"]["confusion"]); cells = sorted([(cm[g, p], g, p) for g in range(3) for p in range(3) if g != p], reverse=True)[:2]
        parts, cats = [], []
        for cnt, g, p in cells:
            idx = [i for i, (y, pr) in enumerate(zip(ref.label.values, s["pred"])) if y == g and pr == p]
            marg = [(max(s["lp"][ref.id.iloc[i]]) - s["lp"][ref.id.iloc[i]][g], i) for i in idx]
            top = [i for _, i in sorted(marg, reverse=True)[:ic["n_error_examples_per_cell"]]]
            cats.append({"gold": LABELS[g], "predicted": LABELS[p], "count": int(cnt), "example_ids": [ref.id.iloc[i] for i in top]})
            parts.append(f'Texts that are really {LABELS[g]} but were labeled {LABELS[p]} ({cnt} cases), for example:\n' +
                         "\n".join(f'- {" ".join(ref.text.iloc[i].split())}' for i in top))
        n_new = min(ic["revisions_per_round"], ic["total_max"] - len(pool_instr)); added = 0
        for j in range(ic["revisions_per_round"] * 3):
            if added >= n_new: break
            prompt = (f"A language model follows this instruction to label the sentiment of short texts as negative, neutral, or positive:\n\n"
                      f'"{b["text"]}"\n\nIt makes recurring mistakes:\n\n' + "\n\n".join(parts) +
                      "\n\nWrite an improved instruction (one to three sentences) that helps avoid these mistakes. It must name the three labels "
                      "negative, neutral, positive. Output only the improved instruction.")
            raw = P.generate(prompt, ic["proposal_seed"] * 1000 + 500 + rnd * 50 + j); text = P.clean(raw)
            bad = P.validate(text, [p["text"] for p in pool_instr])
            L(stage=f"refine_round{rnd}", parent=b["id"], error_categories=cats, prompt=prompt, raw=raw, cleaned=text, rejected=bad)
            if not bad:
                pool_instr.append({"id": f"I{len(pool_instr):02d}", "text": text, "origin": f"refine_round{rnd}_from_{b['id']}", "round": rnd}); added += 1
        prev_f1 = refine_scores[cur_best]["metrics"]["macro_f1"]; score_new(); nb = best(refine_scores)
        gain = refine_scores[nb]["metrics"]["macro_f1"] - prev_f1
        dec = {"round": rnd, "new_candidates": added, "prev_best": cur_best, "new_best": nb, "refine_macro_f1_gain": gain}
        cur_best = nb
        if added == 0: dec.update(decision="stop", reason="no valid revision produced"); stops.append(dec); break
        if gain < ic["min_improvement"]: dec.update(decision="stop", reason=f"gain {gain:.4f} < min_improvement"); stops.append(dec); break
        dec.update(decision="continue" if rnd < ic["refine_rounds_max"] else "stop", reason="improved" if rnd < ic["refine_rounds_max"] else "max rounds"); stops.append(dec)
    L(stage="stopping", decisions=stops); log.close()
    assert len(pool_instr) <= ic["total_max"] and len({p["text"].lower() for p in pool_instr}) == len(pool_instr)

    # ---- selection set (separate): choose B among all candidates, no further revision ----
    sel_scores = {}
    for p in pool_instr:
        m, _, _ = evaluate(sc, p["text"], sel); sel_scores[p["id"]] = m
    tok = {p["id"]: sc.prompt_tokens(p["text"], []) for p in pool_instr}
    for p in pool_instr: p["prompt_tokens"] = tok[p["id"]]
    B = min(sel_scores, key=lambda i: rank_key(sel_scores[i], tok[i], i))
    save_json({"instructions": pool_instr, "B_id": B, "baseline_id": "I00"}, out / "instruction_pool.json")
    save_json({i: {k: v for k, v in s["metrics"].items() if k != "confusion"} | {"confusion": s["metrics"]["confusion"]} for i, s in refine_scores.items()}, out / "refine_scores.json")
    save_json(sel_scores, out / "selection_scores_no_demo.json"); save_json(stops, out / "stopping_decisions.json")
    save_json({"initial_generation": gen_cost_initial, "total_generation": {"calls": P.calls, "seconds": P.gen_seconds, "new_tokens": P.gen_tokens},
               "scoring_stats": sc.stats}, out / "instruction_costs.json")
    print(json.dumps({"n_instructions": len(pool_instr), "B": B, "stops": stops}, indent=1))
    for p in pool_instr:
        print(p["id"], p["origin"], f'refine F1 {refine_scores[p["id"]]["metrics"]["macro_f1"]:.3f} sel F1 {sel_scores[p["id"]]["macro_f1"]:.3f} :: {p["text"]}')


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/experiment.yaml"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache"); ap.add_argument("--results_dir"); main(ap.parse_args())
