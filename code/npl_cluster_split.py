"""
npl_cluster_split.py -- does template overlap across splits inflate B1? (Reviewer 2,
comment 6; hostile second-round review, risk 11).

The released pipeline removes exact (SHA-256) and near (SimHash, Hamming <= 3)
duplicates before a stratified 60/20/20 split, but prompts that share a template with
different fillers can still fall into both train and test. Here the 10,034 deduplicated
xTRam1 prompts are grouped by similarity (connected components of the "similar" graph),
and each group is assigned as a whole to train, validation or test (60/20/20 by group
size, groups in random order, five seeds). B1 (TF-IDF + LinearSVM, as in the main runs)
is retrained on each split, its threshold set at 1% FPR on validation, and recall is
read on test. A random split (every prompt its own group) under the same protocol is the
reference.

Groupings: SimHash Hamming distance <= 12 and <= 16 (64-bit SimHash over word bigrams,
as in data.simhash_dedup), TF-IDF (word 1-2 gram) cosine >= 0.7 and >= 0.5.
At distance <= 16 the graph chains about half of the corpus into one component, so no
meaningful 60/20/20 split exists at that radius; it is reported for completeness.

Output: results/cluster_split/cluster_split.json
Run:    PYTHONPATH=src:code python code/npl_cluster_split.py   (CPU, about 2 min)
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

from hybridguard.canopi import data as D
from hybridguard.canopi.metrics import threshold_at_fpr

SEEDS = (0, 1, 2, 3, 4)
SIMHASH_RADII = (12, 16)
COSINE_THRESHOLDS = (0.7, 0.5)


def _components(n, pairs):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(pairs) == 0:
        return np.arange(n)
    a = np.asarray(pairs)
    m = coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
    return connected_components(m, directed=False)[1]


def simhash_pairs(texts, radius):
    H = np.array([D._simhash(t) for t in texts], dtype=np.uint64)
    b = H.view(np.uint8).reshape(-1, 8)
    pc = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)
    pairs = []
    for i in range(len(H) - 1):
        d = pc[np.bitwise_xor(b[i + 1:], b[i])].sum(1)
        pairs += [(i, i + 1 + j) for j in np.where(d <= radius)[0]]
    return pairs


def cosine_pairs(texts, thr):
    from sklearn.feature_extraction.text import TfidfVectorizer
    V = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(texts)
    S = (V @ V.T).tocoo()
    m = (S.row < S.col) & (S.data >= thr)
    return list(zip(S.row[m], S.col[m]))


def b1_recall(texts, y, groups, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    n = len(texts)
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); rng.shuffle(ug)
    size = collections.Counter(groups.tolist())
    part, cum = {}, 0
    for g in ug:
        f = cum / n
        part[g] = 0 if f < 0.6 else (1 if f < 0.8 else 2)
        cum += size[g]
    p = np.array([part[g] for g in groups])
    tr, va, te = p == 0, p == 1, p == 2
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    svm = LinearSVC(C=1.0).fit(vec.fit_transform([texts[i] for i in np.where(tr)[0]]), y[tr])
    s = svm.decision_function(vec.transform(texts))
    tau = threshold_at_fpr(y[va], s[va])
    return dict(recall_at_1pct_fpr=round(float((s[te & (y == 1)] >= tau).mean()), 4),
                n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
                test_positives=int((te & (y == 1)).sum()))


def main(out="results/cluster_split/cluster_split.json"):
    df = D.load_xtram1()[["text", "label"]].dropna().reset_index(drop=True)
    df = D.simhash_dedup(D.sha256_dedup(df, "text"), "text").reset_index(drop=True)
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    n = len(texts)
    groupings = {"random": np.arange(n)}
    for r in SIMHASH_RADII:
        groupings[f"simhash_hamming_le_{r}"] = _components(n, simhash_pairs(texts, r))
    for t in COSINE_THRESHOLDS:
        groupings[f"tfidf_cosine_ge_{t}"] = _components(n, cosine_pairs(texts, t))
    res = {}
    for name, g in groupings.items():
        size = collections.Counter(g.tolist())
        runs = [b1_recall(texts, y, g, s) for s in SEEDS]
        r = [x["recall_at_1pct_fpr"] for x in runs]
        res[name] = dict(groups=len(size), largest_group=max(size.values()),
                         prompts_in_multi_member_groups=sum(v for v in size.values() if v > 1),
                         recall_mean=round(float(np.mean(r)), 4), recall_sd=round(float(np.std(r, ddof=1)), 4),
                         runs=runs)
        print(f"{name:24s} groups={len(size)} largest={max(size.values())} "
              f"R@1%FPR={np.mean(r):.3f} +- {np.std(r, ddof=1):.3f}", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(n_prompts=n, positives=int(y.sum()), seeds=list(SEEDS),
                   protocol="groups assigned whole to train/val/test 60/20/20 by size in random order; "
                            "B1 = TF-IDF(1-2, min_df 2, sublinear) + LinearSVC(C=1); tau at 1% FPR on val",
                   results=res), open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
