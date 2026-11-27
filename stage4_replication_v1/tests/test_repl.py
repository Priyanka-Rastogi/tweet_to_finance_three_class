import ast, hashlib, json, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
for p in (STAGE / "src", ROOT / "stage3_source_calibration_v1/src", ROOT / "src"): sys.path.insert(0, str(p))
import numpy as np, pandas as pd, pytest, yaml
import repl_stats as R

CFG = yaml.safe_load(open(STAGE / "configs/replication.yaml"))
P = json.load(open(STAGE / "results/prompts_full.json")); POOL = pd.read_csv(ROOT / "data/source_pool.csv").set_index("id")
S1 = [x["text"] for x in json.load(open(ROOT / "results/main/instructions/instruction_pool.json"))["instructions"]]
norm = lambda t: " ".join(t.lower().split())


# ---------- generation is source-only, unique, valid, deterministic, frozen ----------
def test_generator_reads_only_the_source_pool():
    tree = ast.parse((STAGE / "src/make_families.py").read_text()); doc = ast.get_docstring(tree)
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != doc]
    for bad in ("target", "source_test", "holdout", "calib_dev", "calib_fit", "financial"): assert not any(bad in c for c in consts), bad
    assert CFG["data"]["pool"] == "data/source_pool.csv"
    src = (STAGE / "src/make_families.py").read_text(); assert "read_csv(ROOT / cfg[\"data\"][\"pool\"])" in src


def test_twelve_unique_valid_families_none_equal_stage1_instructions():
    fams = json.load(open(STAGE / "results/families.json"))["families"]; assert len(fams) == 12
    texts = [f["instruction_text"] for f in fams]; assert len({norm(t) for t in texts}) == 12 and not ({norm(t) for t in texts} & {norm(t) for t in S1})
    import re; ban = set(yaml.safe_load(open(ROOT / "configs/experiment.yaml"))["instructions"]["banned_words"])
    for t in texts:
        w = re.findall(r"[a-z']+", t.lower()); assert 8 <= len(w) <= 90 and all(l in w for l in ("negative", "neutral", "positive")) and not set(w) & ban and t[-1] in '.!?"'


def test_prompt_manifest_matches_frozen_hash_and_structure():
    assert hashlib.sha256((STAGE / "results/prompts_full.json").read_bytes()).hexdigest() == (STAGE / "logs/prompts_frozen.sha256").read_text().split()[0]
    assert len(P) == 36 and len({p["prompt_hash"] for p in P}) == 36
    for f in sorted({p["family"] for p in P}):
        v = {p["variant"]: p for p in P if p["family"] == f}; assert set(v) == {"v0", "v3", "v6"}
        assert len({x["instruction_text"] for x in v.values()}) == 1                        # identical instruction within a family
        for name, n in (("v0", 0), ("v3", 3), ("v6", 6)):
            ids = v[name]["demo_ids"]; assert len(ids) == n == len(v[name]["demos"]) and set(ids) <= set(POOL.index) and len(set(ids)) == n
            assert POOL.loc[ids, "label"].tolist() == [0, 1, 2] * (n // 3)                    # balanced, fixed class-interleaved order
            assert [d[0] for d in v[name]["demos"]] == POOL.loc[ids, "text"].tolist()
        assert v["v6"]["demo_ids"][:0] == [] and len(set(v["v3"]["demo_ids"]) | set(v["v6"]["demo_ids"])) >= 6


def test_generation_is_deterministic_for_logged_attempts():
    """Rebuild the exact stage-1 proposal prompt from the logged example ids + style hint, regenerate with the logged seed, compare with the logged cleaned text."""
    from instructions import Proposer
    from common import load_yaml
    from scoring import Scorer
    sc = Scorer(str(STAGE / "cache_test_tmp")); Pr = Proposer(sc, load_yaml("configs/experiment.yaml")["instructions"])
    log = [json.loads(l) for l in open(STAGE / "results/family_generation_log.jsonl")]; accepted = [r for r in log if not r["rejected"]][:2]; assert len(accepted) == 2
    for r in accepted:
        ex = POOL.loc[r["example_ids"]]
        shown = "\n".join(f'Text: {" ".join(t.split())}\nLabel: {l}' for t, l in zip(ex.text, ex.label_name))
        prompt = (f"Here are labeled examples of short texts:\n\n{shown}\n\nWrite one instruction (one to three sentences) telling a language model "
                  f"how to label the sentiment of a new short text as negative, neutral, or positive. {r['style_hint']} Output only the instruction.")
        regenerated = Pr.generate(prompt, CFG["families"]["proposal_seed"] * 1000 + r["attempt"])
        assert regenerated == r["raw"], (r["attempt"], regenerated[:80], r["raw"][:80])          # bitwise-identical generation
        assert Pr.clean(regenerated) == r["cleaned"]


# ---------- guards / isolation ----------
def test_guard_refuses_without_frozen_calibrators(tmp_path):
    import score4 as S
    (tmp_path / "logs").mkdir(); (tmp_path / "results").mkdir()
    with pytest.raises(SystemExit, match="REFUSED"): S.frozen_guard(tmp_path)
    (tmp_path / "results/fitted_calibrators.json").write_text("{}"); (tmp_path / "logs/calibrators_frozen.sha256").write_text("0" * 64 + " x\n")
    with pytest.raises(SystemExit, match="REFUSED"): S.frozen_guard(tmp_path)
    (tmp_path / "logs/calibrators_frozen.sha256").write_text(hashlib.sha256(b"{}").hexdigest() + " x\n"); S.frozen_guard(tmp_path)


def test_fit_code_never_reads_evaluation_sets_and_moderator_is_uncalibrated_dev_only():
    tree = ast.parse((STAGE / "src/fit_select4.py").read_text()); doc = ast.get_docstring(tree)
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != doc]
    for bad in ("holdout", "source_test", "target", "predictions"): assert not any(bad in c for c in consts), bad
    src = (STAGE / "src/fit_select4.py").read_text(); assert 'm = float(np.mean(preds["C0"] == 1))' in src and 'cfg["data"]["dev"]' in src


def test_cache_isolation_and_original_artifacts():
    from scoring import Scorer
    sc = Scorer(str(STAGE / "cache_test_tmp")); assert Path(sc.cache_path).resolve().parent == (STAGE / "cache_test_tmp").resolve()
    rec = {l.rstrip("\n").split("  ", 1)[1]: l.split("  ", 1)[0] for l in open(STAGE / "original_artifacts_sha256.txt")}
    assert hashlib.sha256((ROOT / "cache/main/scores.jsonl").read_bytes()).hexdigest() == rec["cache/main/scores.jsonl"]
    assert hashlib.sha256((ROOT / "stage3_source_calibration_v1/results/fitted_calibrators.json").read_bytes()).hexdigest() == rec["stage3_source_calibration_v1/results/fitted_calibrators.json"]


def test_stage3_data_reused_unchanged():
    rec = {l.rstrip("\n").split("  ", 1)[1]: l.split("  ", 1)[0] for l in open(STAGE / "original_artifacts_sha256.txt")}
    for f in ("calib_fit", "calib_dev", "source_holdout_v2"):
        assert hashlib.sha256((ROOT / f"stage3_source_calibration_v1/data/{f}.csv").read_bytes()).hexdigest() == rec[f"stage3_source_calibration_v1/data/{f}.csv"]


# ---------- estimators on synthetic data with a known answer ----------
def synth(effect_starved, effect_balanced, k=12, per=3, seed=0):
    r = np.random.default_rng(seed); fam = np.repeat(np.arange(k), per); m = np.where(r.random(k * per) < 0.5, r.uniform(0, 0.08, k * per), r.uniform(0.25, 0.33, k * per))
    e = np.where(m <= 0.10, effect_starved, effect_balanced) + r.normal(0, 0.01, k * per); return fam, m, e


def cluster_ci(fam, m, e, tv, g, R_=400, seed=1):
    r = np.random.default_rng(seed); k = fam.max() + 1; stats = []
    for _ in range(R_):
        mult = np.bincount(r.integers(0, k, k), minlength=k); stats.append(R.hypotheses(m, e, tv, g, fam, mult))
    return {h: tuple(np.nanpercentile([s[h] for s in stats], [2.5, 97.5])) for h in ("H1", "H2", "H3", "H4", "H5")}


def test_estimators_recover_planted_effect_and_null_and_flag_untestable():
    fam, m, e = synth(0.25, 0.0); tv = np.where(m <= 0.1, -0.2, 0.0); obs = R.hypotheses(m, e, tv, e, fam, np.ones(12))
    assert abs(obs["H1"] - 0.25) < 0.02 and abs(obs["H2"]) < 0.02 and obs["H4"] < -0.15 and obs["H3"] > 0.5
    ci = cluster_ci(fam, m, e, tv, e); nfam = {k: R.n_families(fam, v) for k, v in R.strata(m).items()}
    v = R.verdicts(obs, ci, nfam); assert v["H1"] == "SUPPORTED" and v["H2"] == "SUPPORTED" and v["H3"] == "SUPPORTED" and v["H4"] == "SUPPORTED"
    fam0, m0, e0 = synth(0.0, 0.0, seed=2); ci0 = cluster_ci(fam0, m0, e0, np.zeros_like(e0), e0); o0 = R.hypotheses(m0, e0, np.zeros_like(e0), e0, fam0, np.ones(12))
    assert R.verdicts(o0, ci0, {k: R.n_families(fam0, vv) for k, vv in R.strata(m0).items()})["H1"] == "NOT SUPPORTED"          # null is not called a gain
    m_all_bal = np.full_like(m, 0.3); nf = {k: R.n_families(fam, vv) for k, vv in R.strata(m_all_bal).items()}
    assert nf["starved"] == 0 and R.verdicts(obs, ci, nf)["H1"] == "NOT TESTABLE" and R.verdicts(obs, ci, nf)["H4"] == "NOT TESTABLE"   # empty stratum flagged, not refuted


def test_neutral_heavy_prompts_excluded_from_balanced_stratum():
    """Amendment 1 regression: m = 0.86 (neutral over-predicting) must not count as near-balanced."""
    m = np.array([0.0, 0.10, 0.15, 0.20, 0.33, 0.4667, 0.47, 0.72, 0.86]); S = R.strata(m)
    assert S["starved"].tolist() == [True, True, False, False, False, False, False, False, False]
    assert S["balanced"].tolist() == [False, False, False, True, True, True, False, False, False]
    assert S["neutral_heavy"].tolist() == [False] * 6 + [True] * 3
    assert not (S["starved"] & S["balanced"]).any() and not (S["balanced"] & S["neutral_heavy"]).any()


def test_family_mean_averages_within_family_first_and_respects_multiplicity():
    fam = np.array([0, 0, 0, 1]); vals = np.array([1.0, 1.0, 1.0, 0.0]); mask = np.ones(4, bool)
    assert abs(R.family_mean(vals, fam, mask, np.array([1, 1])) - 0.5) < 1e-12              # family means 1 and 0 -> 0.5 (not 0.75 prompt-weighted)
    assert abs(R.family_mean(vals, fam, mask, np.array([3, 1])) - 0.75) < 1e-12              # multiplicity weights families
    assert np.isnan(R.family_mean(vals, fam, np.zeros(4, bool), np.array([1, 1])))
    assert R.n_families(fam, np.array([True, True, False, False])) == 1


def test_cluster_bootstrap_resamples_families_not_prompts():
    src = (STAGE / "src/analyze4.py").read_text()                       # must exist: no silent pass
    assert "rng.integers(0, K, K)" in src and "mult = np.bincount(" in src and "R.hypotheses(" in src


def test_zz_cleanup():
    import shutil; shutil.rmtree(STAGE / "cache_test_tmp", ignore_errors=True)
