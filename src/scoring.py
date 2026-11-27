"""Frozen-model conditional log-likelihood scoring of the three complete answers.
Qwen weights are never updated. Query gold labels are never an argument of any scoring function."""
import json, time, hashlib
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import ROOT, LABELS, load_yaml, sha

MC = load_yaml("configs/model.yaml")


class Scorer:
    def __init__(self, cache_name, device="cuda", mc=MC):
        self.mc = mc; self.pp = mc["preprocessing"]; self.device = device
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        self.tok = AutoTokenizer.from_pretrained(mc["model"], revision=mc["revision"])
        dt = {"float32": torch.float32, "bfloat16": torch.bfloat16}[mc["dtype"]]
        self.model = AutoModelForCausalLM.from_pretrained(mc["model"], revision=mc["revision"], torch_dtype=dt).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        assert self.trainable_params == 0 and not self.model.training
        self.total_params = sum(p.numel() for p in self.model.parameters())
        self.meta = {"model": mc["model"], "revision": mc["revision"], "scoring": mc["scoring_version"], "labels": mc["labels"],
                     "pp": self.pp, "dtype": mc["dtype"]}
        self.meta_hash = sha(self.meta)
        self.answer_ids = [self.tok(l, add_special_tokens=False).input_ids for l in LABELS]
        self.answer_lens = [len(a) for a in self.answer_ids]
        self.cache_path = ROOT / "cache" / cache_name / "scores.jsonl"; self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in open(self.cache_path):
                try:
                    r = json.loads(line); self.cache[r["k"]] = r["lp"]
                except json.JSONDecodeError:   # torn last line after a crash
                    pass
        self.stats = {"forward_examples": 0, "cache_hits": 0, "tokens": 0, "forward_seconds": 0.0, "batches": 0, "nominal_examples": 0, "nominal_tokens": 0}

    # ---------- prompt construction ----------
    def trunc(self, text, n):
        if self.pp["newline_to_space"]:
            text = " ".join(text.split())
        ids = self.tok(text, add_special_tokens=False).input_ids
        return text if len(ids) <= n else self.tok.decode(ids[:n])

    def messages(self, instruction, demos, query):
        instr = self.trunc(instruction, self.pp["max_instruction_tokens"])
        block = "".join(f"Text: {self.trunc(t, self.pp['max_demo_tokens'])}\nSentiment: {l}\n\n" for t, l in demos)
        user = block + f"Text: {self.trunc(query, self.pp['max_query_tokens'])}\nSentiment:"
        return [{"role": "system", "content": instr}, {"role": "user", "content": user}]

    def prefix_ids(self, instruction, demos, query):
        s = self.tok.apply_chat_template(self.messages(instruction, demos, query), tokenize=False, add_generation_prompt=True)
        return self.tok(s, add_special_tokens=False).input_ids

    def prompt_tokens(self, instruction, demos):
        """Fixed prompt cost: tokens of instruction+demos+scaffold with an empty query (tie-break key 3)."""
        return len(self.prefix_ids(instruction, demos, ""))

    def key(self, ids):
        return self.meta_hash[:16] + hashlib.sha1(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()

    # ---------- scoring ----------
    @torch.no_grad()
    def _fast(self, batch_ids):
        """One forward per example (valid iff every label is a single token): logits at last real prefix position."""
        L = max(len(x) for x in batch_ids); pad = self.tok.pad_token_id
        ids = torch.full((len(batch_ids), L), pad, dtype=torch.long); am = torch.zeros((len(batch_ids), L), dtype=torch.long)
        for i, x in enumerate(batch_ids):
            ids[i, :len(x)] = torch.tensor(x); am[i, :len(x)] = 1          # right padding + attention mask
        ids, am = ids.to(self.device), am.to(self.device)
        h = self.model.model(input_ids=ids, attention_mask=am).last_hidden_state
        last = h[torch.arange(len(batch_ids)), am.sum(1) - 1]
        lp = torch.log_softmax(self.model.lm_head(last).float(), -1)
        return torch.stack([lp[:, a[0]] for a in self.answer_ids], 1).double().cpu().numpy()

    @torch.no_grad()
    def score_general(self, prefix_list, batch_size=16):
        """Reference scorer: builds prefix+answer sequences, explicit causal shift and answer mask, sums answer-token log-probs."""
        out = np.zeros((len(prefix_list), 3)); pad = self.tok.pad_token_id
        for s in range(0, len(prefix_list), batch_size):
            seqs, masks, owner = [], [], []
            for i in range(s, min(s + batch_size, len(prefix_list))):
                for k, a in enumerate(self.answer_ids):
                    seqs.append(prefix_list[i] + a); masks.append([0] * len(prefix_list[i]) + [1] * len(a)); owner.append((i, k))
            L = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), L), pad); am = torch.zeros((len(seqs), L), dtype=torch.long); mk = torch.zeros((len(seqs), L))
            for j, (x, m) in enumerate(zip(seqs, masks)):
                ids[j, :len(x)] = torch.tensor(x); am[j, :len(x)] = 1; mk[j, :len(m)] = torch.tensor(m, dtype=torch.float)
            ids, am, mk = ids.to(self.device), am.to(self.device), mk.to(self.device)
            logits = self.model(input_ids=ids, attention_mask=am).logits.float()
            lp = torch.log_softmax(logits[:, :-1], -1).gather(2, ids[:, 1:, None])[..., 0]   # lp[t] = log P(token t+1 | <=t)
            tot = (lp * mk[:, 1:]).sum(1).double().cpu().numpy()                             # mask aligned to the predicted token
            for j, (i, k) in enumerate(owner):
                out[i, k] = tot[j]
        return out

    def score(self, instruction, demos, items):
        """items: list of (id, text) -- no labels. Returns {id: [lp_neg, lp_neu, lp_pos]} (sum of answer-token log-probs)."""
        assert all(len(it) == 2 for it in items)
        pref = {i: self.prefix_ids(instruction, demos, t) for i, t in items}
        keys = {i: self.key(p) for i, p in pref.items()}
        self.stats["nominal_examples"] += len(items); self.stats["nominal_tokens"] += sum(len(p) for p in pref.values())
        res, todo = {}, []
        for i, _ in items:
            if keys[i] in self.cache:
                res[i] = self.cache[keys[i]]; self.stats["cache_hits"] += 1
            else:
                todo.append(i)
        todo.sort(key=lambda i: len(pref[i]))
        bt, bs = self.mc["batching"]["max_tokens_per_batch"], self.mc["batching"]["max_batch_size"]
        fast = all(n == 1 for n in self.answer_lens); pos = 0
        f = open(self.cache_path, "a")
        while pos < len(todo):
            end = pos + 1
            while end < len(todo) and end - pos < bs and (end - pos + 1) * len(pref[todo[end]]) <= bt:
                end += 1
            ids = todo[pos:end]; t0 = time.time()
            lp = self._fast([pref[i] for i in ids]) if fast else self.score_general([pref[i] for i in ids])
            if self.device == "cuda":
                torch.cuda.synchronize()
            self.stats["forward_seconds"] += time.time() - t0; self.stats["batches"] += 1
            self.stats["forward_examples"] += len(ids); self.stats["tokens"] += sum(len(pref[i]) for i in ids)
            for i, r in zip(ids, lp):
                res[i] = [float(x) for x in r]; self.cache[keys[i]] = res[i]
                f.write(json.dumps({"k": keys[i], "lp": res[i]}) + "\n")
            f.flush(); pos = end
        f.close()
        return res

    @staticmethod
    def predict(lp):
        """argmax of summed log-prob in float64; exact ties -> lowest index."""
        return int(np.argmax(np.asarray(lp, dtype=np.float64)))   # np.argmax returns the first max => lowest index


def macro_metrics(y, p, k=3):
    y = np.asarray(y); p = np.asarray(p)
    cm = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    tp = np.diag(cm).astype(float); prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()), "precision": prec.tolist(), "recall": rec.tolist(),
            "f1": f1.tolist(), "support": cm.sum(1).tolist(), "confusion": cm.tolist()}
