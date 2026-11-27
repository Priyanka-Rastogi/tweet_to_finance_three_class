"""Build fixed, verified CSV manifests for tweet_eval/sentiment (source) and
financial_phrasebank/sentences_allagree (target). Seed 42. No target labels used downstream
for optimization; they are only stored for final evaluation."""
import io, sys, zipfile, json
from pathlib import Path
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, LABELS, load_yaml, text_hash, save_json

cfg = load_yaml("configs/data.yaml"); SEED = cfg["seed"]; OUT = ROOT / cfg["out_dir"]; OUT.mkdir(exist_ok=True)
COLS = ["id", "text", "original_label", "label", "label_name", "domain", "original_split", "text_hash"]


def readme_label_names(repo, rev, config):
    import yaml, re
    t = open(hf_hub_download(repo, "README.md", repo_type="dataset", revision=rev)).read()
    front = yaml.safe_load(t.split("---")[1])
    for c in front["dataset_info"]:
        if c["config_name"] == config:
            lab = [f for f in c["features"] if f["name"] == "label"][0]
            return {int(k): v for k, v in lab["dtype"]["class_label"]["names"].items()}
    raise KeyError(config)


def load_tweets():
    c = cfg["tweet_eval"]
    names = readme_label_names(c["repo"], c["revision"], c["config"])
    assert names == {0: "negative", 1: "neutral", 2: "positive"}, names   # verified, not assumed
    frames = []
    for split in ["train", "validation", "test"]:
        p = hf_hub_download(c["repo"], f"sentiment/{split}-00000-of-00001.parquet", repo_type="dataset", revision=c["revision"])
        d = pd.read_parquet(p); d["original_split"] = split; d["orig_idx"] = np.arange(len(d)); frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["original_label"] = d["label"].astype(int)
    d["label_name"] = d["original_label"].map(names)
    d["label"] = d["label_name"].map({n: i for i, n in enumerate(LABELS)})
    d["id"] = d.apply(lambda r: f"tw_{r.original_split}_{r.orig_idx:05d}", axis=1)
    return d, names


def load_phrasebank():
    c = cfg["phrasebank"]
    names = readme_label_names(c["repo"], c["revision"], c["config"])
    assert names == {0: "negative", 1: "neutral", 2: "positive"}, names
    z = hf_hub_download(c["repo"], c["archive"], repo_type="dataset", revision=c["revision"])
    raw = zipfile.ZipFile(z).read(c["member"]).decode(c["encoding"])
    rows = []
    for i, line in enumerate(raw.split("\n")):
        line = line.rstrip("\r")
        if not line.strip():
            continue
        s, lab = line.rsplit("@", 1)       # same rule as the legacy loader
        rows.append((i, s.strip(), lab.strip()))
    d = pd.DataFrame(rows, columns=["orig_idx", "text", "label_name"])
    assert set(d.label_name) == set(LABELS), set(d.label_name)
    inv = {v: k for k, v in names.items()}
    d["original_label"] = d.label_name.map(inv)           # the HF integer id from README metadata
    d["label"] = d.label_name.map({n: i for i, n in enumerate(LABELS)})
    d["original_split"] = "train"                          # HF exposes only one split
    d["id"] = d.orig_idx.map(lambda i: f"fpb_{i:05d}")
    return d, names


def dedupe_source(d, stats):
    d = d.copy(); d["text_hash"] = d.text.map(text_hash)
    stats["raw_rows"] = len(d)
    stats["missing_text"] = int((d.text.str.strip() == "").sum()); d = d[d.text.str.strip() != ""]
    # drop any text whose normalized hash occurs in >1 official split (leakage guard), or with conflicting labels
    nsplit = d.groupby("text_hash").original_split.nunique(); cross = nsplit[nsplit > 1].index
    nlab = d.groupby("text_hash").label.nunique(); conflict = nlab[nlab > 1].index
    drop = set(cross) | set(conflict)
    stats["dropped_cross_split_or_label_conflict_hashes"] = len(drop)
    d = d[~d.text_hash.isin(drop)]
    before = len(d); d = d.sort_values("id").drop_duplicates("text_hash", keep="first")
    stats["dropped_within_split_duplicates"] = before - len(d)
    stats["kept_rows"] = len(d)
    return d


def sample(d, split, n_per_class, rng, exclude=()):
    pool = d[(d.original_split == split) & ~d.id.isin(exclude)]
    out = []
    for k in range(3):
        sub = pool[pool.label == k].sort_values("id")
        if len(sub) < n_per_class:
            raise RuntimeError(f"{split} class {k} has {len(sub)} < {n_per_class}")
        out.append(sub.iloc[np.sort(rng.choice(len(sub), n_per_class, replace=False))])
    return pd.concat(out).sort_values("id")


def write(d, name, domain):
    d = d.copy(); d["domain"] = domain
    d = d[COLS]; d.to_csv(OUT / name, index=False, encoding="utf-8"); return d


def main():
    rng = np.random.default_rng(SEED); S = cfg["sizes"]; report = {}
    tw, tw_names = load_tweets(); st = {}
    tw = dedupe_source(tw, st); report["tweet_eval_dedup"] = st
    report["tweet_eval_available"] = {s: tw[tw.original_split == s].label_name.value_counts().to_dict() for s in ["train", "validation", "test"]}
    pool = sample(tw, "train", S["source_pool"], rng)
    refine = sample(tw, "validation", S["source_refine"], rng)
    select = sample(tw, "validation", S["source_select"], rng, exclude=set(refine.id))
    test = sample(tw, "test", S["source_test"], rng)
    sets = {"source_pool.csv": pool, "source_refine.csv": refine, "source_select.csv": select, "source_test.csv": test}
    for n, d in sets.items(): write(d, n, "tweets")
    fp, fp_names = load_phrasebank(); st2 = {}
    fp = dedupe_source(fp, st2); report["phrasebank_dedup"] = st2
    write(fp, "target_financial_phrasebank.csv", "financial_news")
    report["hf_label_names"] = {"tweet_eval": tw_names, "phrasebank": fp_names}
    # ---- validation ----
    allf = {**sets, "target_financial_phrasebank.csv": fp}
    chk = {}
    for n in allf:
        d = pd.read_csv(OUT / n, encoding="utf-8")
        assert list(d.columns) == COLS and d.id.is_unique and d.text_hash.is_unique and d.text.notna().all() and (d.text.str.strip() != "").all()
        assert (d.label_name == d.label.map(dict(enumerate(LABELS)))).all()
        chk[n] = {"n": len(d), "class_counts": d.label_name.value_counts().reindex(LABELS).to_dict()}
    names = list(sets)
    ids = {n: set(pd.read_csv(OUT / n).id) for n in names}; hs = {n: set(pd.read_csv(OUT / n).text_hash) for n in allf}
    ov = {}
    import itertools
    for a, b in itertools.combinations(allf, 2):
        assert not (hs[a] & hs[b]), f"text overlap {a} {b}: {len(hs[a] & hs[b])}"
        ov[f"{a}|{b}"] = 0
    report["files"] = chk; report["pairwise_text_overlap"] = ov
    assert chk["source_pool.csv"]["n"] == 900 and chk["source_refine.csv"]["n"] == 300 and chk["source_select.csv"]["n"] == 300 and chk["source_test.csv"]["n"] == 900
    save_json(report, OUT / "data_report.json"); print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
