import inspect, sys
from pathlib import Path
STAGE = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(STAGE / "src"))
import numpy as np, pytest
from scipy.special import softmax
import calib3 as C

rng = np.random.default_rng(0)


def synth(n=1500, bias=(0.0, -1.5, 0.5), noise=1.0, seed=0):
    r = np.random.default_rng(seed); y = np.repeat(np.arange(3), n // 3); r.shuffle(y)
    logits = r.normal(0, noise, (n, 3)) + 2.0 * np.eye(3)[y] + np.array(bias)      # planted per-class bias
    return C.to_z(logits), y


def test_to_z_is_normalised_shift_invariant_and_keeps_argmax():
    s = rng.normal(-3, 2, (50, 3)); z = C.to_z(s)
    assert np.allclose(np.exp(z).sum(1), 1) and (C.predict(z) == C.predict(s)).all()
    assert np.allclose(C.to_z(s + 7.3), z)                                              # per-example constant shift invariance


def test_c1_matches_prior_and_gauge():
    z, _ = synth(); r = C.fit_prior_match(z)
    assert r["converged"] and r["residual"] <= 1e-6 and abs(sum(r["b"])) < 1e-12
    assert np.allclose(softmax(z + r["b"], axis=1).mean(0), C.PI, atol=1e-6)


def test_c1_invariances_and_identity_case():
    z, _ = synth(); b1 = np.array(C.fit_prior_match(z)["b"]); b2 = np.array(C.fit_prior_match(C.to_z(z + 5.0))["b"])
    assert np.allclose(b1, b2, atol=1e-6)                                                # constant shift of scores
    perm = rng.permutation(len(z)); assert np.allclose(C.fit_prior_match(z[perm])["b"], b1, atol=1e-8)   # example order
    zb = C.to_z(np.log(np.tile(C.PI, (30, 1))))                                          # marginal already uniform
    assert np.allclose(C.fit_prior_match(zb)["b"], 0, atol=1e-6)


def test_c1_recovers_planted_bias_and_changes_predictions_as_expected():
    bias = np.array([0.0, -1.5, 0.5]); z, y = synth(bias=tuple(bias), noise=0.5)
    b = np.array(C.fit_prior_match(z)["b"]); target = -(bias - bias.mean())
    assert np.abs(b - target).max() < 0.5                                                # balanced, symmetric signal -> offsets undo planted bias (loosely)
    acc0 = (C.predict(z) == y).mean(); acc1 = (C.predict(C.apply_c1(z, b)) == y).mean()
    assert acc1 > acc0 and C.predict(C.apply_c1(z, b))[y == 1].mean() < 1.5               # neutral recovered; hand-checked direction
    assert (np.bincount(C.predict(C.apply_c1(z, b)), minlength=3)[1] > np.bincount(C.predict(z), minlength=3)[1])


def test_c2_optimality_gradient_and_uniqueness():
    z, y = synth(); r = C.fit_vector_scale(z, y); Y = np.eye(3)[y]
    assert r["converged"] and r["proj_grad"] <= 1e-6
    w = np.array(r["a"] + r["b"]); L0, g = C.c2_loss_grad(w, z, Y)
    eps = 1e-6; num = np.array([(C.c2_loss_grad(w + eps * np.eye(6)[k], z, Y)[0] - C.c2_loss_grad(w - eps * np.eye(6)[k], z, Y)[0]) / (2 * eps) for k in range(6)])
    assert np.abs(num - g).max() < 1e-6                                                  # analytic gradient == finite differences
    ident = C.c2_loss_grad(np.concatenate([np.ones(3), np.zeros(3)]), z, Y)[0]
    assert r["loss"] <= ident + 1e-12                                                    # beats the regularisation target (identity)
    from scipy.optimize import minimize                                                  # different init -> same optimum (strict convexity)
    lo = [(0.01, 100.0)] * 3 + [(None, None)] * 3
    alt = minimize(lambda v: C.c2_loss_grad(v, z, Y), np.array([3.0, .5, 2.0, 1.0, -1.0, .3]), jac=True, bounds=lo, **C.SOLVER)
    assert np.allclose(alt.x, w, atol=1e-5)


def test_c2_respects_bounds_and_is_deterministic_and_order_invariant():
    z, y = synth(); r1 = C.fit_vector_scale(z, y); r2 = C.fit_vector_scale(z, y); assert r1["a"] == r2["a"] and r1["b"] == r2["b"]
    assert all(0.01 - 1e-12 <= a <= 100 + 1e-12 for a in r1["a"])
    p = rng.permutation(len(z)); r3 = C.fit_vector_scale(z[p], y[p]); assert np.allclose(r3["a"] + r3["b"], r1["a"] + r1["b"], atol=1e-7)
    # strong regularisation target: lam huge -> identity map
    big = C.fit_vector_scale(z, y, lam=1e6); assert np.allclose(big["a"], 1, atol=1e-3) and np.allclose(big["b"], 0, atol=1e-3)


def test_failure_paths_are_reported_not_silent():
    r = C.fit_prior_match(np.zeros((0, 3))); assert r["converged"] is False                # empty data
    r = C.fit_vector_scale(np.full((10, 3), np.nan), np.zeros(10, dtype=int)); assert r["converged"] is False
    r = C.fit_prior_match(np.tile([-0.1, -50.0, -50.0], (20, 1)))                          # degenerate: neutral/positive mass ~0, cannot hit pi within solver limits?
    assert isinstance(r["converged"], bool)


def test_gated_choice_rules():
    mk = lambda f, a: {"macro_f1": f, "accuracy": a}
    dev = {"C0": mk(0.50, .5), "C1": mk(0.509, .6), "C2": mk(0.520, .5)}
    assert C.gated_choice(dev, {"C1": True, "C2": True}) == ("C2", ["C2"])                 # C1 gain 0.009 < 0.01 -> not adopted; C2 adopted
    dev["C1"] = mk(0.52, .6); assert C.gated_choice(dev, {"C1": True, "C2": True})[0] == "C1"   # tie on F1 -> higher accuracy
    dev["C2"] = mk(0.52, .6); assert C.gated_choice(dev, {"C1": True, "C2": True})[0] == "C1"   # full tie -> C1 before C2
    assert C.gated_choice(dev, {"C1": False, "C2": False}) == ("C0", [])                    # failed calibrators -> fallback C0
    dev2 = {"C0": mk(0.5, .5), "C1": mk(0.51, .5), "C2": mk(0.40, .5)}
    assert C.gated_choice(dev2, {"C1": True, "C2": True}) == ("C1", ["C1"]) and C.gated_choice({"C0": mk(.5, .5), "C1": mk(.505, .5), "C2": mk(.4, .5)}, {"C1": True, "C2": True})[0] == "C0"
    assert C.gated_choice({"C0": mk(.5, .5), "C1": mk(.51, .5), "C2": mk(.4, .5)}, {"C1": True, "C2": True})[0] == "C1"   # exactly +0.01 adopts (tolerance)


def test_no_gold_access_paths_and_no_learned_preprocessing():
    assert list(inspect.signature(C.fit_prior_match).parameters) == ["z", "pi"]            # C1 cannot receive labels
    assert list(inspect.signature(C.fit_vector_scale).parameters)[:2] == ["z", "y"]        # C2 receives labels: the fit-set labels only (checked in fit_select tests)
    src = (STAGE / "src/calib3.py").read_text(); assert "read_csv" not in src and "open(" not in src
    assert list(inspect.signature(C.to_z).parameters) == ["s"]                              # parameter-free input transform


def test_metrics_hand_example():
    m = C.summarize([0, 0, 1, 2], [0, 1, 1, 1]); assert m["accuracy"] == 0.5 and m["confusion"] == [[1, 1, 0], [0, 1, 0], [0, 1, 0]]
    assert abs(m["f1"][0] - 2 / 3) < 1e-12 and m["f1"][2] == 0 and abs(m["tv_pred_vs_gold"] - 0.5 * (abs(.25 - .5) + abs(.75 - .25) + abs(0 - .25))) < 1e-12


def test_converged_decided_by_optimality_not_solver_flag():
    """Amendment 1 regression: smoke prompt P02 gave an optimal C2 fit (proj-grad ~6e-9) but scipy returned status ABNORMAL (ftol=1e-15)."""
    import pandas as pd
    sd = STAGE / "results_smoke/scores"
    if not (sd / "P02__calib_fit.csv").exists(): pytest.skip("smoke scores not present")
    fit = pd.read_csv(STAGE / "data/calib_fit.csv", usecols=["id", "label"]).groupby("label").head(30).reset_index(drop=True)
    s = pd.read_csv(sd / "P02__calib_fit.csv", float_precision="round_trip").set_index("id").loc[fit.id][["lp_negative", "lp_neutral", "lp_positive"]].values
    r = C.fit_vector_scale(C.to_z(s), fit.label.values)
    assert r["proj_grad"] <= 1e-6 and r["converged"] is True
    assert r["solver_success"] is False, "solver status no longer reproduces the ABNORMAL case; test no longer guards the amendment"
    # and the criterion still rejects a genuinely non-optimal point: one L-BFGS iteration only
    from scipy.optimize import minimize
    z = C.to_z(s); Y = np.eye(3)[fit.label.values]
    one = minimize(lambda w: C.c2_loss_grad(w, z, Y), np.concatenate([np.ones(3), np.zeros(3)]), jac=True, bounds=[(.01, 100.)] * 3 + [(None, None)] * 3, method="L-BFGS-B", options={"maxiter": 1})
    _, g = C.c2_loss_grad(one.x, z, Y); assert C.projected_grad_norm(one.x, g, np.array([.01] * 3 + [-np.inf] * 3), np.array([100.] * 3 + [np.inf] * 3)) > 1e-6
