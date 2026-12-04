"""
npl_blocking_sensitivity.py -- R1.5: sensitivity of the blocking rule to its three
parameters, detector-free (no model needed, CPU).

For each setting, two numbers:
  benign_blocked : inputs blocked among the 2,749 benign inputs (and the 40 Gulf
                   Arabizi sentences), the cost side;
  attack_caught  : share of attacked inputs the rule blocks, over the same 300 test
                   positives, seeds, sigmas and R = 8 restarts (2x) as the abstain
                   experiment, for the uncertified operators it targets (spacing, leet,
                   smallcap_oom, spacing+leet, leet+tr39, smallcap+zero_width).
Parameters varied one at a time around the chosen setting (LATIN_SHARE 0.9,
SPACED_RUN 5, lexicon min_share 0.7 / min_count 3).
Output: results/sensitivity/blocking_sensitivity.csv
"""
import csv, os, random, sys
sys.path[:0] = [os.path.join(os.path.dirname(__file__), "..", "src"), os.path.dirname(__file__)]
import numpy as np
import abstain as AB
import npl_ablation_experiment as A
import npl_adaptive_budget as BG
import npl_abstain_experiment as E

OPS = ("spacing", "leet", "smallcap_oom", "spacing+leet", "leet+tr39", "smallcap+zero_width")
GRID = [dict(param="chosen")] + \
       [dict(param="LATIN_SHARE", value=v) for v in (0.8, 0.95)] + \
       [dict(param="SPACED_RUN", value=v) for v in (4, 6, 8)] + \
       [dict(param="min_share", value=v) for v in (0.5, 0.6, 0.8, 0.9)] + \
       [dict(param="min_count", value=v) for v in (2, 5, 10)]


def main(out="results/sensitivity", R=8):
    _, Xtr, ytr, Xv, yv, Xte, yte, ben = E.load_all(load_sota=False)
    return run(Xtr, ytr, Xte, yte, ben, out=out, R=R)


def run(Xtr, ytr, Xte, yte, ben, out="npl_sens_out", R=8):
    os.makedirs(out, exist_ok=True)
    pos = [Xte[i] for i in np.where(np.asarray(yte) == 1)[0]][:300]
    allb = [t for k, T in ben.items() if k not in ("arabizi", "alnum") for t in T]
    assert len(allb) == 2749, len(allb)
    ops = BG._ops_for_sweep()
    attacked = {}
    for name in OPS:
        L = []
        for r in range(R):
            for sg in A.SIGMAS:
                rng = random.Random(BG._seed(name, r, sg))
                L += [ops[name]["fn"](t, rng, sg) for t in pos]
        attacked[name] = L
    rows = []
    for g in GRID:
        AB.LATIN_SHARE, AB.SPACED_RUN = 0.9, 5
        kw = dict(min_share=0.7, min_count=3)
        if g["param"] == "LATIN_SHARE": AB.LATIN_SHARE = g["value"]
        if g["param"] == "SPACED_RUN": AB.SPACED_RUN = g["value"]
        if g["param"] in ("min_share", "min_count"): kw[g["param"]] = g["value"]
        lex = AB.build_lexicon(Xtr, ytr, **kw)
        b = E._signal_vectors(allb, lex)["core_s2lex"]
        az = E._signal_vectors(ben["arabizi"], lex)["core_s2lex"]
        row = dict(param=g["param"], value=g.get("value", ""), lexicon_size=len(lex),
                   benign_blocked=int(b.sum()), benign_n=len(allb), arabizi_blocked=int(az.sum()), arabizi_n=len(az))
        for name in OPS:
            row["caught_" + name] = round(float(E._signal_vectors(attacked[name], lex)["core_s2lex"].mean()), 4)
        rows.append(row)
        print(row, flush=True)
    with open(os.path.join(out, "blocking_sensitivity.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
