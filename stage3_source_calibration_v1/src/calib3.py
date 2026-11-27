"""srccal-v1 calibrators (our implementations; see docs/PROTOCOL_STAGE3.md). Pure numpy/scipy; no I/O, no datasets.
Inputs are summed answer log-likelihoods s (n,3); calibrators operate on z = log_softmax over the 3 answer strings."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, logsumexp, softmax

LABELS = ["negative", "neutral", "positive"]
PI = np.full(3, 1.0 / 3.0)
SOLVER = dict(method="L-BFGS-B", options=dict(maxiter=2000, ftol=1e-15, gtol=1e-10, maxcor=10))
C1_TOL, C2_TOL = 1e-6, 1e-6
A_BOUNDS = (0.01, 100.0)
LAMBDA = 1e-3


def to_z(s):
    return log_softmax(np.asarray(s, dtype=np.float64), axis=-1)


def predict(scores):
    """argmax; exact ties -> lowest index (negative < neutral < positive)."""
    return np.argmax(np.asarray(scores, dtype=np.float64), axis=-1)


# ---------------- C1: prior matching (bias-only) ----------------
def _b_from_theta(t):
    return np.array([t[0], t[1], -t[0] - t[1]])


def c1_objective(b, z, pi=PI):
    u = z + b; lse = logsumexp(u, axis=1); return float(lse.mean() - pi @ b)


def fit_prior_match(z, pi=PI):
    """min_b F(b) = mean_i logsumexp(z_i + b) - pi.b,  sum(b) = 0.  Optimum: mean_i softmax(z_i + b) = pi."""
    z = np.asarray(z, dtype=np.float64); pi = np.asarray(pi, dtype=np.float64)

    def f(t):
        b = _b_from_theta(t); u = z + b; lse = logsumexp(u, axis=1); p = np.exp(u - lse[:, None])
        gb = p.mean(0) - pi
        return lse.mean() - pi @ b, np.array([gb[0] - gb[2], gb[1] - gb[2]])
    try:
        res = minimize(f, np.zeros(2), jac=True, **SOLVER)
    except Exception as e:                                   # failure handling: report FAILED, never silent
        return {"b": [0.0, 0.0, 0.0], "converged": False, "solver_success": False, "n_iter": 0, "residual": float("nan"), "message": f"exception: {e}"}
    b = _b_from_theta(res.x); resid = float(np.max(np.abs(softmax(z + b, axis=1).mean(0) - pi)))
    return {"b": b.tolist(), "converged": bool(np.isfinite(resid) and resid <= C1_TOL),   # Amendment 1: optimality decides, solver status is recorded only
             "solver_success": bool(res.success),
            "n_iter": int(res.nit), "residual": resid, "message": str(res.message)}


def apply_c1(z, b):
    return np.asarray(z, dtype=np.float64) + np.asarray(b, dtype=np.float64)


# ---------------- C2: vector scaling ----------------
def c2_loss_grad(w, z, Y, lam=LAMBDA):
    """L(a,b) = mean_i -log softmax(a*z_i + b)[y_i] + lam*(||a-1||^2 + ||b||^2). w = [a(3), b(3)]. Returns (L, grad)."""
    n = len(z); a, b = w[:3], w[3:]; u = z * a + b; lse = logsumexp(u, axis=1); lp = u - lse[:, None]
    L = -(lp * Y).sum() / n + lam * (((a - 1) ** 2).sum() + (b ** 2).sum())
    d = (np.exp(lp) - Y) / n
    return float(L), np.concatenate([(d * z).sum(0) + 2 * lam * (a - 1), d.sum(0) + 2 * lam * b])


def projected_grad_norm(w, g, lo, hi):
    pg = g.copy()
    for k in range(len(w)):
        if w[k] <= lo[k] + 1e-12 and g[k] > 0: pg[k] = 0
        if w[k] >= hi[k] - 1e-12 and g[k] < 0: pg[k] = 0
    return float(np.max(np.abs(pg)))


def fit_vector_scale(z, y, lam=LAMBDA, a_bounds=A_BOUNDS):
    z = np.asarray(z, dtype=np.float64); Y = np.eye(3)[np.asarray(y)]
    lo = np.array([a_bounds[0]] * 3 + [-np.inf] * 3); hi = np.array([a_bounds[1]] * 3 + [np.inf] * 3)
    w0 = np.concatenate([np.ones(3), np.zeros(3)])
    try:
        res = minimize(lambda w: c2_loss_grad(w, z, Y, lam), w0, jac=True, bounds=list(zip(lo, hi)), **SOLVER)
    except Exception as e:
        return {"a": [1.0] * 3, "b": [0.0] * 3, "converged": False, "solver_success": False, "n_iter": 0, "proj_grad": float("nan"), "message": f"exception: {e}", "bounds_active": False, "loss": float("nan")}
    L, g = c2_loss_grad(res.x, z, Y, lam); pg = projected_grad_norm(res.x, g, lo, hi); a = res.x[:3]
    return {"a": a.tolist(), "b": res.x[3:].tolist(), "converged": bool(np.isfinite(pg) and pg <= C2_TOL),   # Amendment 1
             "solver_success": bool(res.success),
            "n_iter": int(res.nit), "proj_grad": pg, "message": str(res.message), "bounds_active": bool(np.any(a <= a_bounds[0] + 1e-9) or np.any(a >= a_bounds[1] - 1e-9)), "loss": L}


def apply_c2(z, a, b):
    return np.asarray(z, dtype=np.float64) * np.asarray(a, dtype=np.float64) + np.asarray(b, dtype=np.float64)


# ---------------- source gate / choice ----------------
ORDER = {"C0": 0, "C1": 1, "C2": 2}
DELTA_ADOPT = 0.01


def gated_choice(dev, converged, delta=DELTA_ADOPT):
    """dev: {'C0': {'macro_f1','accuracy'}, 'C1': ..., 'C2': ...}; converged: {'C1': bool, 'C2': bool}. Returns (choice, adopted list)."""
    ref = dev["C0"]["macro_f1"]
    adopted = [c for c in ("C1", "C2") if converged.get(c, False) and dev[c]["macro_f1"] - ref >= delta - 1e-12]
    cand = ["C0"] + adopted

    def key(c):   # macro-F1 desc, accuracy desc (ties within 1e-12), order
        return (-round(dev[c]["macro_f1"] / 1e-12) * 1e-12, -round(dev[c]["accuracy"] / 1e-12) * 1e-12, ORDER[c])
    return min(cand, key=key), adopted


# ---------------- metrics ----------------
def confusion(y, p):
    cm = np.zeros((3, 3), dtype=int); np.add.at(cm, (np.asarray(y), np.asarray(p)), 1); return cm


def summarize(y, p):
    cm = confusion(y, p); tp = np.diag(cm).astype(float); pp, rr = cm.sum(0), cm.sum(1)
    pr = np.divide(tp, pp, out=np.zeros(3), where=pp > 0); rc = np.divide(tp, rr, out=np.zeros(3), where=rr > 0)
    f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(3), where=(pr + rc) > 0); ps, gs = pp / pp.sum(), rr / rr.sum()
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()), "precision": pr.tolist(), "recall": rc.tolist(), "f1": f1.tolist(), "support": rr.tolist(),
            "predicted_count": pp.tolist(), "predicted_share": ps.tolist(), "gold_share": gs.tolist(), "tv_pred_vs_gold": float(0.5 * np.abs(ps - gs).sum()), "confusion": cm.tolist()}
