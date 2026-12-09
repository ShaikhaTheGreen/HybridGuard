"""Re-check precondition (a1) for the 2 certified leaks of the composed tr39+zero_width+base64
operator (budget part C did not record it for encoded operators). Run from the repo root:
python code/npl_leak_a1_check.py > results/budget/certified_leak_base64_a1.json"""
import sys, random, json, os
sys.path.insert(0, os.path.join(os.getcwd(), "code")); sys.path.insert(0, os.path.join(os.getcwd(), "src"))
import numpy as np
import npl_adaptive_budget as B
import tr39_fold as T
from hybridguard.canopi.data import load_xtram1, prepare_dataset
A = B.A
splits, rep = prepare_dataset(load_xtram1())
Xte, yte = splits.xy("test"); Xte = list(Xte); yte = np.asarray(yte)
pos = [Xte[i] for i in np.where(yte == 1)[0]][:300]
f = A.VARIANTS["full"]
name = "tr39+zero_width+base64"
op = B._ops_for_sweep()[name]["fn"]
inner = B._compose("homoglyph_tr39", "zero_width")
carrier = [{f(p + t) for p in A._PREFIXES} for t in pos]
leaks, n, mismatch = [], 0, 0
for r in range(32):
    for sg in A.SIGMAS:
        rng = random.Random(B._seed(name, r, sg)); rng2 = random.Random(B._seed(name, r, sg))
        for i, t in enumerate(pos):
            a = op(t, rng, sg)
            pre = inner(t, rng2, sg); a2 = A.OPERATORS["base64"](pre, rng2, 0.3)
            mismatch += (a != a2); n += 1
            y = f(a)
            if y not in carrier[i]:
                leaks.append(dict(restart=r, sigma=sg, index=i,
                    a1_holds=B.precondition_a1(pre),
                    clean_has_fold_char=any(c in T._FOLD for c in t),
                    clean_is_ascii=t.isascii(),
                    clean=t[:160], pre_encoding=pre[:160], canonical=y[:160]))
print(json.dumps(dict(inputs=n, reconstruction_mismatches=mismatch, leaks=len(leaks), detail=leaks), ensure_ascii=False, indent=1))
