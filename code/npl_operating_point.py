"""
npl_operating_point.py -- small facts for the revision text (2026-12-03):
  1. per detector: AUROC on the xTRam1 test split (threshold-free), recall and FPR at
     the frozen 1%-FPR threshold, and for B3 (InjecGuard) recall/FPR at its native 0.5;
  2. xTRam1 size raw / after SHA-256 dedup / after SimHash near-dup removal (R2.6);
  3. CPU time per prompt of c+ and of the abstain rule on the 2,749 benign inputs.
Prints one JSON blob and writes it to out_dir/operating_point.json.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np


def main(out_dir="npl_op_out"):
    from sklearn.metrics import roc_auc_score
    from hybridguard.canopi.data import load_xtram1, sha256_dedup, simhash_dedup
    import npl_ablation_experiment as A
    import npl_abstain_experiment as E
    import abstain as AB

    os.makedirs(out_dir, exist_ok=True)
    dets, Xtr, ytr, Xv, yv, Xte, yte, benign = E.load_all()
    yv, yte = np.asarray(yv), np.asarray(yte)
    out = {"detectors": {}}
    for d, fn in dets.items():
        sv, st = np.asarray(fn(list(Xv))), np.asarray(fn(list(Xte)))
        thr = float(A.threshold_at_fpr(yv, sv))
        row = dict(auroc_test=round(float(roc_auc_score(yte, st)), 4), thr_1pct=thr,
                   recall_test_at_thr=round(float((st[yte == 1] >= thr).mean()), 4),
                   fpr_test_at_thr=round(float((st[yte == 0] >= thr).mean()), 4),
                   score_min=float(st.min()), score_max=float(st.max()))
        if "InjecGuard" in d:
            row.update(recall_test_at_0_5=round(float((st[yte == 1] >= 0.5).mean()), 4),
                       fpr_test_at_0_5=round(float((st[yte == 0] >= 0.5).mean()), 4))
        out["detectors"][d] = row
        print(d, row)
    raw = load_xtram1()
    df = raw[["text", "label"]].dropna().reset_index(drop=True)
    d1 = sha256_dedup(df, "text")
    d2 = simhash_dedup(d1, "text")
    out["xtram1_sizes"] = dict(raw=len(raw), after_sha256=len(d1), after_simhash=len(d2),
                               simhash_max_hamming=3, simhash_shingle="word bigrams, 64-bit")
    print("sizes", out["xtram1_sizes"])
    T = [t for k in ("xtram1_test_neg", "notinject", "deepset_benign", "multilingual", "mixed_script", "encoded")
         for t in benign[k]]
    lex = AB.build_lexicon(Xtr, ytr)
    f = A.VARIANTS["full"]
    reps = {}
    for name, g in [("c_plus", lambda t: f(t)), ("abstain_core_s2lex", lambda t: AB.abstain(t, True, lex))]:
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            for t in T:
                g(t)
            ts.append((time.perf_counter() - t0) / len(T) * 1000)
        reps[name] = dict(ms_per_prompt_median=round(float(np.median(ts)), 3), runs=[round(x, 3) for x in ts])
    out["timing_ms"] = dict(n=len(T), **reps)
    print("timing", out["timing_ms"])
    json.dump(out, open(os.path.join(out_dir, "operating_point.json"), "w"), indent=2)
    return out


if __name__ == "__main__":
    main()
