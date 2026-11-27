"""Stage 3: build calib_fit / calib_dev / source_holdout_v2 from official tweet_eval TRAIN. Reuses stage-1 loading/de-dup code unchanged
(read-only import). Aborts on ANY id or normalised-text overlap with every previously used subset (and the target) or between new splits."""
import itertools, json, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, yaml
import prep_data as P                                   # stage-1 module: load_tweets, dedupe_source (not modified)
from common import text_hash, save_json

cfg = yaml.safe_load(open(STAGE / "configs/calibration_stage3.yaml")); OUT = STAGE / "data"; OUT.mkdir(exist_ok=True)
PRIOR = {n: ROOT / f"data/{n}.csv" for n in ["source_pool", "source_refine", "source_select", "source_test", "target_financial_phrasebank"]}


def main():
    tw, names = P.load_tweets(); st = {}; tw = P.dedupe_source(tw, st)
    prior = {n: pd.read_csv(p, encoding="utf-8") for n, p in PRIOR.items()}
    prior_hashes = set().union(*[set(d.text_hash) for d in prior.values()]); prior_ids = set().union(*[set(d.id) for d in prior.values()])
    train = tw[(tw.original_split == "train") & ~tw.text_hash.isin(prior_hashes) & ~tw.id.isin(prior_ids)]
    avail = train.label_name.value_counts().to_dict(); rng = np.random.default_rng(np.random.SeedSequence(cfg["splits"]["seed_entropy"]))
    used = set(); out = {}
    for name in cfg["splits"]["order"]:
        k = cfg["splits"]["per_class"][name]; d = P.sample(train, "train", k, rng, exclude=used); used |= set(d.id); out[name] = d
    for name, d in out.items():
        d = d.copy(); d["domain"] = "tweets"; d = d[P.COLS]; d.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8"); out[name] = d
    # ---- validation: abort on any overlap ----
    allsets = {**{f"prior:{n}": d for n, d in prior.items()}, **{f"new:{n}": d for n, d in out.items()}}
    rep = {"tweet_eval_dedup": st, "train_available_after_exclusions": avail, "files": {}, "pairwise_overlap_checked": 0}
    for n, d in out.items():
        d = pd.read_csv(OUT / f"{n}.csv", encoding="utf-8")
        assert list(d.columns) == P.COLS and d.id.is_unique and d.text_hash.is_unique and d.text.notna().all() and (d.text.str.strip() != "").all()
        assert (d.label_name == d.label.map(dict(enumerate(P.LABELS)))).all() and (d.text.map(text_hash) == d.text_hash).all() and set(d.original_split) == {"train"}
        assert (d.label.value_counts() == cfg["splits"]["per_class"][n]).all() and len(d) == 3 * cfg["splits"]["per_class"][n]
        rep["files"][n] = {"n": len(d), "class_counts": d.label_name.value_counts().reindex(P.LABELS).to_dict()}
    for (a, da), (b, db) in itertools.combinations(allsets.items(), 2):
        if a.startswith("prior:") and b.startswith("prior:"): continue
        ov_t, ov_i = set(da.text_hash) & set(db.text_hash), set(da.id) & set(db.id); rep["pairwise_overlap_checked"] += 1
        if ov_t or ov_i: raise SystemExit(f"ABORT overlap {a} vs {b}: {len(ov_t)} text hashes, {len(ov_i)} ids")
    save_json(rep, OUT / "split_report.json")
    (OUT / "DATASET_README.md").write_text(f"""# Stage 3 source splits (srccal-v1)
Built by `src/build_splits.py` (config `configs/calibration_stage3.yaml`, frozen before building). Source: official `cardiffnlp/tweet_eval` sentiment **train** split, revision `{P.cfg['tweet_eval']['revision']}`,
after the stage-1 de-duplication (texts in >1 official split, conflicting labels, within-split duplicates removed). Labels: 0 negative, 1 neutral, 2 positive (verified from the dataset card in stage 1; re-asserted here).
Sampling: without replacement, `numpy.random.SeedSequence({cfg['splits']['seed_entropy']})`, sequentially `calib_fit` → `calib_dev` → `source_holdout_v2`, class-balanced. Examples whose id **or normalised text hash** appears in `source_pool`, `source_refine`, `source_select`, `source_test` or the Financial PhraseBank target were excluded before sampling.
Available train examples per class after exclusions: {avail}.
| file | n | per class | role |
|---|---|---|---|
| calib_fit.csv | 1500 | 500 | fits C1/C2 only |
| calib_dev.csv | 900 | 300 | source gate / selection only |
| source_holdout_v2.csv | 900 | 300 | source-generalization check; never used to fit, select, revise or refit |
Validation (asserted; any failure aborts): schema, unique ids/hashes, label↔name, exact counts, **zero overlap by id and normalised-text hash against all five prior subsets and between the three new files** ({rep['pairwise_overlap_checked']} pairs checked). Licence/citation: as `data/DATASET_README.md` (TweetEval; SemEval-2017 Task 4, CC BY 3.0 per the dataset card).
""")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
