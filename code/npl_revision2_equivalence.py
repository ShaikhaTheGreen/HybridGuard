"""
npl_revision2_equivalence.py -- do the two changes of the second revision to c* alter any
number reported in the paper?

The changes are (1) variation selectors 17 to 256 (U+E0100..U+E01EF) are removed like
selectors 1 to 16, and (2) the decoder's readability test counts Unicode space separators
as printable. The output of c* can differ from the first revision only if an input or a
decoded layer contains one of those selectors, or if the two readability tests disagree on
a decoded span. This script compares c+ under both versions on
  * every candidate of the random-search harnesses (same enumeration and seeds as
    npl_decoder_equivalence.py): all operators x 32 restarts x 4 intensities x 300 positives;
  * the 604 test positives, the 2,749 benign inputs and the 984 code snippets;
  * every other input behind a reported number: the xTRam1 training and validation
    splits (the thresholds are frozen on the latter), the whole deepset corpus
    (injections included), the JailbreakBench behaviors, and the curated Arabic, Spanish
    and romanized-Arabic sets of the cross-lingual study.
For the candidates the comparison is made through that condition, which is much cheaper than
running c+ twice; the fixed inputs are run through both versions in full.
The score-guided attacker (npl_strong_attack) is not replayed here. Its edits replace a
letter by an ASCII digit or symbol (leet), insert ASCII spaces, or apply ROT13 to words,
and it adds no encoding, no variation selector and no non-ASCII space.

CPU; needs the public HF datasets.
Run:  PYTHONPATH=src:code python code/npl_revision2_equivalence.py
Writes results/composition/revision2_equivalence.json
"""
import argparse
import glob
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
from npl_composition_checks import _former_readable, _former_strip  # noqa: E402
from npl_uncertified_ops import NEW_OPS  # noqa: E402

NEW = C._readable, C._strip_special_blocks
OPS = {k: v["fn"] for k, v in B._ops_for_sweep().items()}
OPS.update(NEW_OPS)
POS, HIT = None, [False]
SEL = {chr(i) for i in range(0xE0100, 0xE01F0)}


def _probe(decoded):
    a, b = NEW[0](decoded), _former_readable(decoded)
    if a != b or (a and not SEL.isdisjoint(a)):
        HIT[0] = True
    return a


def differs_possible(t):
    HIT[0] = not SEL.isdisjoint(t)
    C._readable = _probe
    try:
        C.canon(t)
    finally:
        C._readable = NEW[0]
    return HIT[0]


def differs_full(t):
    new = A.v_full(t)
    C._readable, C._strip_special_blocks = _former_readable, _former_strip
    try:
        old = A.v_full(t)
    finally:
        C._readable, C._strip_special_blocks = NEW
    return old != new


def _init(pos):
    global POS
    POS = pos


def _work(job):
    op, r = job
    n = hit = 0
    for sg in A.SIGMAS:
        rng = random.Random(B._seed(op, r, sg))
        for t in POS:
            n += 1
            hit += differs_possible(OPS[op](t, rng, sg))
    return op, n, hit


def _texts(slices):
    return [t for v in slices.values() for t in v] if isinstance(slices, dict) else list(slices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    import npl_certificate_all_positives as M
    import npl_code_benign as K
    positives, benign = M.load_texts()
    fixed = positives + [t for v in benign.values() for t in v]
    code = _texts(K.load_code_benign())
    from hybridguard.canopi.data import load_xtram1, prepare_dataset, load_deepset, load_jbb
    import multilingual_injections as ML
    splits, _ = prepare_dataset(load_xtram1())
    other = dict(xtram1_train=list(splits.xy("train")[0]), xtram1_validation=list(splits.xy("val")[0]),
                 deepset_all=load_deepset()["text"].tolist(), jailbreakbench_behaviors=load_jbb()["text"].tolist(),
                 arabic=ML.AR_POSITIVES + ML.AR_NEGATIVES, spanish=ML.ES_POSITIVES + ML.ES_NEGATIVES,
                 romanized_arabic=list(ML.AR_ROMANIZED_NATURAL))
    with mp.Pool(a.procs, initializer=_init, initargs=(positives[:300],)) as p:
        res = p.map(_work, [(op, r) for op in sorted(OPS) for r in range(32)], chunksize=1)
    by = {}
    for op, n, h in res:
        c = by.setdefault(op, dict(candidates=0, may_differ=0))
        c["candidates"] += n
        c["may_differ"] += h
    rep = dict(by_operator=by, candidates_total=sum(v["candidates"] for v in by.values()),
               candidates_that_may_differ=sum(v["may_differ"] for v in by.values()),
               benign_and_positives=len(fixed), benign_and_positives_that_differ=sum(map(differs_full, fixed)),
               code_snippets=len(code), code_snippets_that_differ=sum(map(differs_full, code)),
               other_evaluation_inputs={k: dict(n=len(v), differ=sum(map(differs_full, v)))
                                        for k, v in other.items()})
    rep["other_evaluation_inputs_total"] = sum(v["n"] for v in rep["other_evaluation_inputs"].values())
    rep["other_evaluation_inputs_that_differ"] = sum(v["differ"] for v in rep["other_evaluation_inputs"].values())
    out = os.path.join(os.path.dirname(_HERE), "results", "composition")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "revision2_equivalence.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps({k: v for k, v in rep.items() if k != "by_operator"}, indent=2))


if __name__ == "__main__":
    main()
