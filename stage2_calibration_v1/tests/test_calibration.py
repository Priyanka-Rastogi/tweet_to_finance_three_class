import hashlib, inspect, json, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; ROOT = STAGE.parent
sys.path.insert(0, str(STAGE / "src")); sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pytest, yaml
import calibration as C

CFG = yaml.safe_load(open(STAGE / "configs/calibration.yaml"))


# ---------- pure-function tests ----------
def test_softmax_stable_finite_sums_to_one():
    for lp in ([-1000.0, -1001.0, -1002.0], [-1e4, 0.0, -1e4], [0.0, 0.0, 0.0], [-3.2, -0.1, -7.5]):
        p = C.softmax(lp); assert np.isfinite(p).all() and abs(p.sum() - 1) < 1e-12 and (p >= 0).all()
    assert np.allclose(C.softmax([0.0, 0.0, 0.0]), 1 / 3)
    p = C.softmax(np.array([[-1.0, -2.0, -3.0], [-5.0, -1.0, -1.0]])); assert np.allclose(p.sum(1), 1)


def test_bias_vector_is_mean_of_probabilities_not_of_logprobs():
    cf = np.array([[-0.1, -2.5, -3.0], [-2.0, -0.2, -1.5], [-1.0, -1.0, -1.0]])
    q = C.bias_vector(cf); manual = np.mean([np.exp(r) / np.exp(r).sum() for r in cf], axis=0)
    assert np.allclose(q, manual) and abs(q.sum() - 1) < 1e-12
    assert not np.allclose(q, C.softmax(cf.mean(0)))     # guards against averaging log-likelihoods instead of probabilities


def test_uniform_bias_leaves_predictions_unchanged():
    rng = np.random.default_rng(0); s = rng.normal(-3, 2, (500, 3))
    cal = C.calibrated_scores(s, np.full(3, 1 / 3)); assert (C.predict(cal) == C.predict(s)).all()
    assert np.allclose(cal - s, np.log(3))               # constant shift only


def test_synthetic_case_calibration_flips_prediction():
    s = np.array([-1.0, -1.2, -3.0]); q = np.array([0.7, 0.2, 0.1])      # prompt strongly prefers 'negative' on content-free input
    assert C.predict(s) == 0 and C.predict(C.calibrated_scores(s, q)) == 1   # hand-computed: -0.643, 0.409, -0.697
    assert np.allclose(C.calibrated_scores(s, q), s - np.log(q))


def test_epsilon_floor_and_tie_rule_and_strength():
    out = C.calibrated_scores([-1.0, -1.0, -1.0], [0.0, 1.0, 0.0]); assert np.isfinite(out).all()
    assert np.allclose(out[0], -1 - np.log(1e-8))
    assert C.predict(C.calibrated_scores([-1.0, -1.0, -1.0], [1 / 3] * 3)) == 0     # exact tie -> lowest index
    assert np.allclose(C.calibrated_scores([-1, -1, -1], [.5, .3, .2], strength=0.0), -1)   # strength 0 = no calibration
    assert CFG["strength"] == 1.0 and CFG["epsilon"] == 1e-8 and CFG["content_free_inputs"] == ["N/A", "[MASK]", ""]


def test_no_gold_labels_or_datasets_in_calibration_interfaces():
    for f in (C.softmax, C.bias_vector, C.calibrated_scores, C.predict, C.estimate_bias, C.calibration_key, C.prompt_hash):
        names = set(inspect.signature(f).parameters)
        assert not names & {"label", "labels", "gold", "y", "df", "data", "target", "y_true"}, (f.__name__, names)
    src = (STAGE / "src/calibration.py").read_text()
    assert "read_csv" not in src and "source_test" not in src and "financial_phrasebank" not in src


def test_calibration_key_covers_all_inputs():
    base = dict(model_meta_hash="m", instruction="I", demos=[("a", "positive")], cf_inputs=["N/A", "[MASK]", ""], eps=1e-8, strength=1.0)
    k0 = C.calibration_key(**base)
    for change in ({"model_meta_hash": "m2"}, {"instruction": "I2"}, {"demos": [("b", "positive")]}, {"demos": [("a", "negative")]}, {"demos": []},
                   {"cf_inputs": ["N/A"]}, {"cf_inputs": ["N/A", "", "[MASK]"]}, {"eps": 1e-6}, {"strength": 0.5}):
        assert C.calibration_key(**{**base, **change}) != k0, change
    assert C.calibration_key(**base) == k0


# ---------- scorer-based tests (GPU) ----------
@pytest.fixture(scope="module")
def sc():
    from scoring import Scorer
    s = Scorer(str(STAGE / "cache_test_tmp")); yield s


DEMOS = [("great day #happy", "positive"), ("meh whatever", "neutral"), ("worst service ever", "negative")]
INSTR = "Classify the sentiment of the text as exactly one of: negative, neutral, positive."


def test_cf_extraction_single_vs_joint_agree_and_valid(sc):
    cf_joint, q, lens = C.estimate_bias(sc, INSTR, DEMOS, CFG["content_free_inputs"])
    assert cf_joint.shape == (3, 3) and np.isfinite(cf_joint).all() and (cf_joint <= 0).all()
    assert abs(q.sum() - 1) < 1e-12 and (q > 0).all()
    for i, t in enumerate(CFG["content_free_inputs"]):
        single = np.array(sc._fast([sc.prefix_ids(INSTR, DEMOS, t)])[0])
        assert np.abs(single - cf_joint[i]).max() < 5e-5            # stage-1 documented tolerance
    assert len(set(lens)) >= 2                                        # inputs genuinely differ in token length (padding exercised)


def test_only_query_text_is_replaced(sc):
    a = sc.messages(INSTR, DEMOS, "N/A"); b = sc.messages(INSTR, DEMOS, "some real query")
    assert a[0] == b[0] and a[1]["content"].startswith(b[1]["content"].split("Text: some real query")[0])
    assert a[1]["content"].endswith("Text: N/A\nSentiment:") and b[1]["content"].endswith("Text: some real query\nSentiment:")


def test_cache_isolation(sc):
    assert Path(sc.cache_path).resolve().parent == (STAGE / "cache_test_tmp").resolve()
    assert (ROOT / "cache/main") not in Path(sc.cache_path).resolve().parents
    rec = {l.split("  ", 1)[1].strip(): l.split("  ", 1)[0] for l in open(STAGE / "original_artifacts_sha256.txt")}
    h = hashlib.sha256((ROOT / "cache/main/scores.jsonl").read_bytes()).hexdigest()
    assert h == rec["cache/main/scores.jsonl"]                        # stage-1 cache untouched
    # scorer cache key differs for different content-free text / demos
    k = lambda d, t: sc.key(sc.prefix_ids(INSTR, d, t))
    assert len({k(DEMOS, "N/A"), k(DEMOS, "[MASK]"), k(DEMOS, ""), k([], "N/A"), k(DEMOS[::-1], "N/A")}) == 5


def test_cleanup():
    import shutil; shutil.rmtree(STAGE / "cache_test_tmp", ignore_errors=True)


def test_regression_stage1_scores_read_bitwise_exact():
    """Bug: pandas' default float parser altered stage-1 saved scores by 1 ulp. load_orig must equal exact Python parsing for every value."""
    import csv, run_calibration as R
    path = ROOT / "results/main/predictions/B__target.csv"
    rows = list(csv.DictReader(open(path))); ids = [r["id"] for r in rows]
    df = R.load_orig(path, ids)
    exact = np.array([[float(r["lp_negative"]), float(r["lp_neutral"]), float(r["lp_positive"])] for r in rows])
    assert (df[["lp_negative", "lp_neutral", "lp_positive"]].values == exact).all()           # bitwise
    import pandas as pd
    default = pd.read_csv(path).set_index("id").loc[ids][["lp_negative", "lp_neutral", "lp_positive"]].values
    assert (default != exact).any(), "default parser no longer differs; test no longer guards the fix"
