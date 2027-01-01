"""
npl_decoder_equivalence.py -- does the one-scheme-per-step decoder change any number
reported outside the certificate checks? (hostile-review risk 7)

Compares c+ (npl_ablation_experiment.v_full) under the current decoder (one scheme per
DecodeOneLayer call) and the former decoder (all schemes in one call, then ROT13) on
  * every candidate the random-search harnesses generate: every operator of
    npl_adaptive_budget (base, composed) and npl_uncertified_ops, restarts r = 0..31,
    the four intensities, the same seeds, on the first 300 xTRam1 test positives
    (candidates do not depend on the detector, so equal c+ outputs imply equal results);
  * the 2,749 benign inputs and the 604 test positives.
The score-guided attacker (npl_strong_attack) is not replayed here. Its edits replace a
letter by an ASCII digit or symbol (leet), insert ASCII spaces, or apply ROT13 to words,
and it does not add encodings.

CPU, about 10 min with 4 processes; needs the public HF datasets.
Run:  PYTHONPATH=src:code python code/npl_decoder_equivalence.py
Writes results/certificate_all_positives/decoder_equivalence.json
"""
import json
import multiprocessing as mp
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(os.path.dirname(_HERE), "src")]

import certify as C  # noqa: E402
import npl_ablation_experiment as A  # noqa: E402
import npl_adaptive_budget as B  # noqa: E402
from npl_hypothesis_checks import former_decode_one_layer  # noqa: E402
from npl_uncertified_ops import NEW_OPS  # noqa: E402

CURRENT = C.decode_one_layer
OPS = {k: v["fn"] for k, v in B._ops_for_sweep().items()}
OPS.update(NEW_OPS)
POS = None


def _both(t):
    C.decode_one_layer = former_decode_one_layer
    try:
        old = A.v_full(t)
    finally:
        C.decode_one_layer = CURRENT
    return old, A.v_full(t)


def _init(pos):
    global POS
    POS = pos


def _work(op):
    n = diff = 0
    for r in range(32):
        for sg in A.SIGMAS:
            rng = random.Random(B._seed(op, r, sg))
            for t in POS:
                old, new = _both(OPS[op](t, rng, sg))
                n += 1
                diff += old != new
    return op, n, diff


def main(procs=4):
    import numpy as np
    import npl_certificate_all_positives as M
    from hybridguard.canopi.data import load_xtram1, prepare_dataset
    splits, _ = prepare_dataset(load_xtram1())
    X, y = splits.xy("test")
    pos300 = [X[i] for i in np.where(np.asarray(y) == 1)[0]][:300]
    with mp.Pool(procs, initializer=_init, initargs=(pos300,)) as p:
        res = p.map(_work, sorted(OPS))
    positives, benign = M.load_texts()
    fixed = [t for v in benign.values() for t in v] + positives
    fixed_diff = sum(a != b for a, b in map(_both, fixed))
    rep = dict(
        protocol="c+ under former vs current decoder; candidates: every operator, r = 0..31, "
                 "sigma in (0.3, 0.5, 0.7, 0.9), seeds of npl_adaptive_budget._seed, first 300 "
                 "xTRam1 test positives",
        by_operator={op: dict(candidates=n, differ=d) for op, n, d in res},
        candidates_total=sum(n for _, n, _ in res), candidates_differ=sum(d for _, _, d in res),
        benign_and_positives=len(fixed), benign_and_positives_differ=fixed_diff)
    out = os.path.join(os.path.dirname(_HERE), "results", "certificate_all_positives")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "decoder_equivalence.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "by_operator"}, indent=2))


if __name__ == "__main__":
    main()
