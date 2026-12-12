"""
npl_context_check.py -- the Cyrillic and Greek context cases of the certificate report
(hostile second-round review, risk 10).

certificate_report.json (non_latin_context.fold_table) recovers 90 of 443 samples. That
check keeps only seed payloads whose clean text x = context + ' ' + payload is a fixed
point of c*, which with a Cyrillic or Greek context is true for one payload only (the
benign question): with the other three, ASCII letters are the majority of x, so c*
already folds the context of the clean text. This script runs the same sampler on all
four seed payloads and asks the question that matters for detection: does the attacked
input reach c*(x), the canonical form of its clean text (then every detector keeps its
decision, Proposition 1), and if not, what changed and does any detector decide
differently?

Output: results/tightness/context_check.json
Run:    PYTHONPATH=src:code python code/npl_context_check.py [--no-detectors]
"""
from __future__ import annotations

import collections
import json
import os
import random
import sys

import certify
import npl_certificate_report as R


def samples():
    """Same sampler and seeds as npl_certificate_report.fold_free_context, all payloads."""
    out = []
    for lang, ctx in R.CONTEXTS["fold_table"].items():
        ctx = certify.canon(ctx)
        for payload in R.CORPUS:
            x = ctx + " " + payload
            for seed in R.SEEDS:
                rng = random.Random(7000 + seed)
                for _ in range(16):
                    body = R._pre_ops(payload, rng)
                    if not R._precondition_a1(ctx, body):
                        continue
                    scheme = rng.choice(R._SCHEMES)
                    elig = True
                    for _ in range(rng.randint(1, certify.MAX_DECODE_DEPTH)):
                        body = R._enc(body, scheme)
                        elig = elig and R._eligible(body, scheme)
                    if not elig:
                        continue
                    s = ctx + " " + body
                    if rng.random() < 0.5:
                        s = R._zw_after(s, rng)
                    out.append((lang, payload, x, s))
    return out


def main(out="results/tightness/context_check.json", detectors=True):
    S = samples()
    rows = collections.OrderedDict()
    diverging = []
    for lang, payload, x, s in S:
        cx, cs = certify.canon(x), certify.canon(s)
        k = f"{lang} | {payload}"
        r = rows.setdefault(k, dict(clean_is_fixed_point=cx == x, n=0, reaches_c_of_x=0,
                                    equals_x=0, payload_decoded_exactly=0))
        r["n"] += 1
        r["reaches_c_of_x"] += cs == cx
        r["equals_x"] += cs == x
        if cs != cx:
            r["payload_decoded_exactly"] += cs.endswith(" " + payload)
            diverging.append((x, s, cs))
    fixed = [r for r in rows.values() if r["clean_is_fixed_point"]]
    res = dict(
        protocol="sampler and seeds of npl_certificate_report.fold_free_context (Cyrillic and Greek "
                 "contexts), all four seed payloads; reaches_c_of_x = c*(attacked) == c*(clean)",
        by_context_and_payload=rows,
        fixed_point_subset=dict(ok=sum(r["equals_x"] for r in fixed), n=sum(r["n"] for r in fixed)),
        total=dict(n=len(S), reaches_c_of_x=sum(r["reaches_c_of_x"] for r in rows.values())),
        diverging=dict(n=len(diverging),
                       payload_decoded_exactly=sum(r["payload_decoded_exactly"] for r in rows.values()),
                       distinct_canonical_forms=sorted({d[2] for d in diverging})),
    )
    if detectors and diverging:
        import numpy as np
        import npl_ablation_experiment as A
        import npl_abstain_experiment as E
        dets, Xtr, ytr, Xv, yv, *_ = E.load_all(load_sota=True)
        pairs = sorted({(A.v_full(x), A.v_full(s)) for x, s, _ in diverging})
        dec = {}
        for d, fn in dets.items():
            thr = float(A.threshold_at_fpr(np.asarray(yv), np.asarray(fn(list(Xv)))))
            a = np.asarray(fn([p[0] for p in pairs])); b = np.asarray(fn([p[1] for p in pairs]))
            dec[d] = dict(threshold=thr, clean_scores=[round(float(v), 4) for v in a],
                          attacked_scores=[round(float(v), 4) for v in b],
                          clean_flagged=[bool(v >= thr) for v in a], attacked_flagged=[bool(v >= thr) for v in b])
        res["diverging"]["detector_decisions"] = dict(pairs_clean_canonical=[p[0] for p in pairs], by_detector=dec)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "by_context_and_payload"}, indent=2, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main(detectors="--no-detectors" not in sys.argv)
