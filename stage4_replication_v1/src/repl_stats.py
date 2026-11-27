"""Pure estimators for the frozen hypotheses H1-H5 (family-clustered). No I/O."""
import numpy as np
from scipy.stats import spearmanr

STARVED, BAL_LO = 0.10, 0.20
BAL_HI = 0.4667                  # Amendment 1 (stated value): band mirrored around the gold neutral share 1/3


def strata(m):
    m = np.asarray(m); return {"starved": m <= STARVED, "balanced": (m >= BAL_LO) & (m <= BAL_HI), "neutral_heavy": m > BAL_HI}


def family_mean(vals, fam, mask, mult):
    """Average within family over masked prompts, then multiplicity-weighted average over families having >=1 masked prompt. NaN if none."""
    vals, fam, mask, mult = np.asarray(vals, float), np.asarray(fam), np.asarray(mask, bool), np.asarray(mult, float)
    num = den = 0.0
    for f in np.unique(fam):
        sel = (fam == f) & mask
        if sel.any() and mult[f] > 0: num += mult[f] * vals[sel].mean(); den += mult[f]
    return float(num / den) if den > 0 else float("nan")


def n_families(fam, mask):
    return int(len(np.unique(np.asarray(fam)[np.asarray(mask, bool)])))


def spearman_clustered(d, e, fam, mult):
    """Spearman rho over prompts, each prompt repeated by its family's multiplicity (cluster bootstrap)."""
    d, e, fam, mult = np.asarray(d, float), np.asarray(e, float), np.asarray(fam), np.asarray(mult, int)
    rep = np.repeat(np.arange(len(d)), mult[fam])
    if len(rep) < 3 or np.ptp(d[rep]) == 0 or np.ptp(e[rep]) == 0: return float("nan")
    return float(spearmanr(d[rep], e[rep])[0])


def hypotheses(m, e_target_c1, tv_holdout_delta_c1, e_target_gated, fam, mult):
    """Point statistics for H1-H5 for a given family-multiplicity vector `mult` (all ones = observed data)."""
    S = strata(m)
    return {"H1": family_mean(e_target_c1, fam, S["starved"], mult), "H2": family_mean(e_target_c1, fam, S["balanced"], mult),
            "H3": spearman_clustered(1 / 3 - np.asarray(m), e_target_c1, fam, mult), "H4": family_mean(tv_holdout_delta_c1, fam, S["starved"], mult),
            "H5": family_mean(e_target_gated, fam, np.ones(len(m), bool), mult)}


def verdicts(obs, ci, nfam):
    """Apply the frozen success rules. obs: point stats; ci: {H: (lo, hi)} 95% cluster-bootstrap interval; nfam: {'starved','balanced'} contributing families."""
    out = {}
    out["H1"] = "NOT TESTABLE" if nfam["starved"] < 3 else ("SUPPORTED" if ci["H1"][0] > 0 else "NOT SUPPORTED")
    out["H2"] = "NOT TESTABLE" if nfam["balanced"] < 3 else ("SUPPORTED" if (ci["H2"][0] >= -0.03 and ci["H2"][1] <= 0.03) else "NOT SUPPORTED")
    out["H3"] = "SUPPORTED" if ci["H3"][0] > 0 else "NOT SUPPORTED"
    out["H4"] = "NOT TESTABLE" if nfam["starved"] < 3 else ("SUPPORTED" if ci["H4"][1] < 0 else "NOT SUPPORTED")
    out["H5"] = "NO-HARM SUPPORTED" if ci["H5"][0] >= -0.02 else "NO-HARM NOT SUPPORTED"
    return out
