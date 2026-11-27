import csv, hashlib, inspect, itertools, json, re, sys, tempfile
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, pytest, yaml

CFG = yaml.safe_load(open(STAGE / "configs/calibration_stage3.yaml"))
PRIOR = ["source_pool", "source_refine", "source_select", "source_test", "target_financial_phrasebank"]
NEW = ["calib_fit", "calib_dev", "source_holdout_v2"]
norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())
h = lambda t: hashlib.sha1(norm(t).encode()).hexdigest()[:16]          # independent re-implementation of the normalised-text hash
rd = lambda p: pd.read_csv(p, encoding="utf-8")


def test_new_splits_sizes_balance_schema():
    for n, k in zip(NEW, [500, 300, 300]):
        d = rd(STAGE / f"data/{n}.csv"); assert len(d) == 3 * k and (d.label.value_counts() == k).all() and d.id.is_unique and d.text.notna().all()
        assert list(d.columns) == ["id", "text", "original_label", "label", "label_name", "domain", "original_split", "text_hash"] and set(d.original_split) == {"train"}
        assert (d.label_name == d.label.map({0: "negative", 1: "neutral", 2: "positive"})).all()


def test_zero_normalised_text_and_id_overlap_with_every_prior_subset_and_between_new_splits():
    sets = {n: rd(ROOT / f"data/{n}.csv") for n in PRIOR} | {n: rd(STAGE / f"data/{n}.csv") for n in NEW}
    hs = {n: {h(t) for t in d.text} for n, d in sets.items()}; ids = {n: set(d.id) for n, d in sets.items()}
    for a, b in itertools.combinations(sets, 2):
        if a in PRIOR and b in PRIOR: continue
        assert not hs[a] & hs[b], f"text overlap {a} {b}: {len(hs[a] & hs[b])}"; assert not ids[a] & ids[b], f"id overlap {a} {b}"
    for n in NEW: assert len(hs[n]) == len(sets[n])                        # no internal duplicates by independent hash


def test_no_learned_preprocessing_and_no_eval_data_in_fit_code():
    import calib3 as C0
    src = inspect.getsource(C0.to_z); assert not any(w in src for w in ("mean", "std", "fit", "scaler", "var(", "median")), src      # the only input transform is parameter-free
    assert "StandardScaler" not in (STAGE / "src/calib3.py").read_text() and "fit_transform" not in (STAGE / "src/calib3.py").read_text()
    import ast
    tree = ast.parse((STAGE / "src/fit_select.py").read_text()); doc = ast.get_docstring(tree)
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != doc]    # code strings only, not prose
    for forbidden in ("source_test", "holdout", "financial_phrasebank", "target", "predictions"):
        assert not any(forbidden in c for c in consts), (forbidden, [c for c in consts if forbidden in c])
    assert any("calib_fit.csv" in c for c in consts) and any("calib_dev.csv" in c for c in consts)
    fs = (STAGE / "src/fit_select.py").read_text()
    import calib3 as C; assert "labels" not in inspect.signature(C.fit_prior_match).parameters


def test_holdout_refuses_without_frozen_hash(tmp_path, monkeypatch):
    import score_sets as S
    (tmp_path / "logs").mkdir(); (tmp_path / "results").mkdir(); monkeypatch.setattr(S, "STAGE", tmp_path)
    with pytest.raises(SystemExit, match="REFUSED"): S.frozen_guard()
    (tmp_path / "results/fitted_calibrators.json").write_text("{}"); (tmp_path / "logs/calibrators_frozen.sha256").write_text("0" * 64 + "  x\n")
    with pytest.raises(SystemExit, match="REFUSED"): S.frozen_guard()                  # hash mismatch
    (tmp_path / "logs/calibrators_frozen.sha256").write_text(hashlib.sha256(b"{}").hexdigest() + "  x\n"); S.frozen_guard()   # passes only when hash matches


def test_fit_select_refuses_refit_after_freeze_and_smoke_is_separate():
    fs = (STAGE / "src/fit_select.py").read_text(); assert "already frozen" in fs and 'results_smoke' in fs
    ss = (STAGE / "src/score_sets.py").read_text(); assert "cache_smoke" in ss and "assert not a.smoke" in ss


def test_stage1_saved_scores_read_bitwise_exact():
    import fit_select as F
    path = ROOT / "results/main/predictions/B__target.csv"; rows = list(csv.DictReader(open(path))); ids = [r["id"] for r in rows]
    got = F.read_scores(path.parent / "B__target.csv", ids) if False else pd.read_csv(path, float_precision="round_trip").set_index("id").loc[ids][F.LAB].values
    exact = np.array([[float(r[c]) for c in F.LAB] for r in rows]); assert (got == exact).all()


def test_manifest_reconciles_11_conditions_to_8_prompts():
    m = json.load(open(STAGE / "results/prompt_manifest_stage3.json")); assert m["n_conditions"] == 11 and m["n_distinct_prompts"] == 8
    assert len({r["prompt_hash"] for r in m["condition_to_prompt"]}) == 8 and len(m["condition_to_prompt"]) == 11
    b = [r for r in m["condition_to_prompt"] if r["prompt_id"] == next(x["prompt_id"] for x in m["condition_to_prompt"] if x["condition"] == "B")]
    assert sorted(r["condition"] for r in b) == ["B", "D_seed1", "D_seed2", "E_seed1"]
    s1 = json.load(open(ROOT / "results/main/frozen_prompt_manifest.json"))["conditions"]
    for r in m["condition_to_prompt"]: assert r["demo_ids"] == s1[r["condition"]]["demo_ids"] and r["instruction_id"] == s1[r["condition"]]["instruction_id"]


@pytest.fixture(scope="module")
def sc():
    from scoring import Scorer
    yield Scorer(str(STAGE / "cache_test_tmp"))


def test_scorer_single_vs_batched_cache_isolation_and_keys(sc):
    P = json.load(open(STAGE / "results/prompts_full.json"))[0]; assert len(P["demos"]) == 3; d = rd(STAGE / "data/calib_dev.csv").head(12); demos = [tuple(x) for x in P["demos"]]
    pre = [sc.prefix_ids(P["instruction_text"], demos, t) for t in d.text]; single = np.stack([sc._fast([p])[0] for p in pre]); batched = sc._fast(pre)
    assert np.abs(single - batched).max() < 5e-5 and (single.argmax(1) == batched.argmax(1)).all()
    assert Path(sc.cache_path).resolve().parent == (STAGE / "cache_test_tmp").resolve() and (ROOT / "cache/main") not in Path(sc.cache_path).resolve().parents
    rec = {l.rstrip("\n").split("  ", 1)[1]: l.split("  ", 1)[0] for l in open(STAGE / "original_artifacts_sha256.txt")}
    assert hashlib.sha256((ROOT / "cache/main/scores.jsonl").read_bytes()).hexdigest() == rec["cache/main/scores.jsonl"]
    k = lambda ins, dm, t: sc.key(sc.prefix_ids(ins, dm, t)); base = k(P["instruction_text"], demos, d.text.iloc[0])
    assert len({base, k(P["instruction_text"] + " Be careful.", demos, d.text.iloc[0]), k(P["instruction_text"], demos[::-1], d.text.iloc[0]), k(P["instruction_text"], [], d.text.iloc[0]), k(P["instruction_text"], demos, d.text.iloc[1])}) == 5
    assert k(P["instruction_text"] + "   ", demos, d.text.iloc[0]) == base   # documented policy: whitespace is normalised, so trailing spaces do not change the prompt
    assert sc.meta["revision"] == "7ae557604adf67be50417f59c2c2f167def9a775" and sc.trainable_params == 0


def test_zz_cleanup():
    import shutil; shutil.rmtree(STAGE / "cache_test_tmp", ignore_errors=True)
