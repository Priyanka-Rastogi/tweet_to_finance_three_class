"""Stage-2 metrics (pure numpy; independent of stage-1 scoring/analysis code)."""
import numpy as np
LABELS = ["negative", "neutral", "positive"]


def confusion(y, p):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (np.asarray(y), np.asarray(p)), 1); return cm


def summarize(y, p):
    cm = confusion(y, p); tp = np.diag(cm).astype(float); pp, rr = cm.sum(0), cm.sum(1)
    prec = np.divide(tp, pp, out=np.zeros(3), where=pp > 0); rec = np.divide(tp, rr, out=np.zeros(3), where=rr > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    pred_share = pp / pp.sum(); gold_share = rr / rr.sum()
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()), "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
            "support": rr.tolist(), "predicted_count": pp.tolist(), "predicted_share": pred_share.tolist(), "gold_share": gold_share.tolist(),
            "tv_pred_vs_gold": float(0.5 * np.abs(pred_share - gold_share).sum()), "confusion": cm.tolist()}


def majority_reference(y):
    """Descriptive only: constant prediction of the most frequent class in the OBSERVED evaluation distribution (ties -> every tied class listed)."""
    y = np.asarray(y); cnt = np.bincount(y, minlength=3); out = {}
    for k in np.where(cnt == cnt.max())[0]:
        s = summarize(y, np.full(len(y), k)); out[LABELS[k]] = {"accuracy": s["accuracy"], "macro_f1": s["macro_f1"]}
    return {"counts": cnt.tolist(), "constant_predictors_with_max_support": out}
