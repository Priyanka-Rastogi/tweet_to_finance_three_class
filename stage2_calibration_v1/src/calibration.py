"""Contextual calibration (Zhao et al., ICML 2021) adapted to the complete-answer log-likelihood scorer. calib-v1.
Pure functions plus one prompt-level helper. Nothing here accepts gold labels or dataset rows."""
import hashlib, json
import numpy as np

CALIB_VERSION = "calib-v1"


def softmax(lp):
    """Numerically stable softmax over the last axis (the three permitted answer strings)."""
    x = np.asarray(lp, dtype=np.float64); x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x); return e / e.sum(axis=-1, keepdims=True)


def bias_vector(cf_log_likelihoods):
    """cf_log_likelihoods: (n_inputs, 3) summed answer log-likelihoods for the content-free inputs. q = mean of per-input probabilities."""
    return softmax(np.asarray(cf_log_likelihoods, dtype=np.float64)).mean(axis=0)


def calibrated_scores(scores, q, eps=1e-8, strength=1.0):
    """calibrated[y] = s[y] - strength * log(max(q[y], eps)); works on (3,) or (n,3)."""
    return np.asarray(scores, dtype=np.float64) - strength * np.log(np.maximum(np.asarray(q, dtype=np.float64), eps))


def predict(scores):
    """argmax; exact ties -> lowest index (negative < neutral < positive), same rule as stage 1."""
    return np.argmax(np.asarray(scores, dtype=np.float64), axis=-1)


def prompt_hash(instruction, demos):
    return hashlib.sha256(json.dumps([instruction, [list(d) for d in demos]], ensure_ascii=False).encode()).hexdigest()[:16]


def calibration_key(model_meta_hash, instruction, demos, cf_inputs, eps, strength):
    """Key for a stored bias vector: every input that determines q (model/scoring meta, exact prompt, content-free list, eps, strength, version)."""
    blob = json.dumps({"v": CALIB_VERSION, "meta": model_meta_hash, "prompt": prompt_hash(instruction, demos), "cf": list(cf_inputs),
                       "eps": eps, "strength": strength}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def estimate_bias(scorer, instruction, demos, cf_inputs):
    """Score the content-free inputs in the SAME prompt (only the query text replaced) with the verified scorer.
    Returns (cf_lp (n,3), q (3,), per-input prefix token lengths). No labels/dataset rows are accepted."""
    items = [(f"cf{i}", t) for i, t in enumerate(cf_inputs)]
    r = scorer.score(instruction, demos, items)
    cf = np.array([r[i] for i, _ in items]); lens = [len(scorer.prefix_ids(instruction, demos, t)) for t in cf_inputs]
    return cf, bias_vector(cf), lens
