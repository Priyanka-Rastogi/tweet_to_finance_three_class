"""Class-balanced demonstration candidate sets from source-train (pool) examples only.
Random: seeded sampling without replacement. Diverse: TF-IDF -> SVD -> per-class KMeans medoids + farthest-medoid
selection + error-category-representative slots (nearest pool items to refinement-set error centroids)."""
import re, time
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from common import LABELS


def prep(t):
    t = re.sub(r"https?://\S+", " url ", t.lower()); t = re.sub(r"@\w+", " user ", t); t = t.replace("#", " ")
    return " ".join(t.split())


def order_set(per_class):
    """per_class: {label: [row indices in pool order]} -> fixed class-interleaved order."""
    m = len(per_class[0]); return [per_class[k][r] for r in range(m) for k in range(3)]


def random_sets(pool, seed, sizes, n_sets):
    rng = np.random.default_rng(seed); out = {}
    for n in sizes:
        m = n // 3; seen = set(); sets = []
        while len(sets) < n_sets:
            pc = {k: list(rng.choice(np.where(pool.label.values == k)[0], m, replace=False)) for k in range(3)}
            key = tuple(sorted(sum(pc.values(), [])))
            if key in seen: continue
            seen.add(key); sets.append(order_set(pc))
        out[n] = sets
    return out


def diverse_sets(pool, seed, sizes, n_sets, tf, err_idx_by_class):
    """Returns (sets, cost). err_idx_by_class: {gold label: pool-agnostic list of refinement-error texts} (texts only)."""
    t0 = time.time()
    vec = TfidfVectorizer(preprocessor=prep, ngram_range=tuple(tf["ngram_range"]), min_df=tf["min_df"], sublinear_tf=tf["sublinear_tf"])
    X = vec.fit_transform(pool.text.values)
    Z = TruncatedSVD(tf["svd_dim"], random_state=seed).fit_transform(X); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    meds, err_rank = {}, {}
    for k in range(3):
        idx = np.where(pool.label.values == k)[0]; Zk = Z[idx]
        km = KMeans(tf["kmeans_k"], n_init=10, random_state=seed).fit(Zk)
        sizes_c = np.bincount(km.labels_, minlength=tf["kmeans_k"]); order = np.argsort(-sizes_c, kind="stable")
        m = []
        for c in order:   # medoid = member nearest its centroid
            mem = np.where(km.labels_ == c)[0]; d = np.linalg.norm(Zk[mem] - km.cluster_centers_[c], axis=1); m.append(int(idx[mem[np.argmin(d)]]))
        meds[k] = m
        errs = err_idx_by_class.get(k, [])
        if errs:
            E = vec.transform(errs)
            Ez = (E @ vec.transform(pool.text.values[idx]).T).toarray()    # cosine in tf-idf space (rows are L2-normalised)
            err_rank[k] = [int(idx[j]) for j in np.argsort(-Ez.mean(0), kind="stable")]
    out = {}
    for n in sizes:
        m = n // 3; sets = []
        for j in range(n_sets):
            pc = {}
            for k in range(3):
                use_err = j >= n_sets // 2 and k in err_rank
                first = err_rank[k][j - n_sets // 2] if use_err else meds[k][j]
                chosen = [first]
                while len(chosen) < m:                     # farthest-point among medoids from what is already chosen
                    cand = [c for c in meds[k] if c not in chosen]
                    chosen.append(max(cand, key=lambda c: min(1 - float(Z[c] @ Z[s]) for s in chosen)))
                pc[k] = chosen
            sets.append(order_set(pc))
        out[n] = sets
    return out, {"preprocess_seconds": time.time() - t0, "tfidf_vocab": len(vec.vocabulary_)}
