"""
npl_code_benign.py -- benign cost of the full pipeline on source code (Reviewer 2,
comment 4; hostile second-round review, risk 8).

Slice: HumanEvalPack (bigcode/humanevalpack, MIT licence, pinned revision below),
all 164 problems in each of its six languages (Python, C++, Go, Java, JavaScript,
Rust), 984 snippets. Each snippet is the problem prompt (signature and docstring or
comment) followed by the reference solution, i.e. code as a user would paste it.

Measured exactly as Table 5 (npl_ablation_experiment.benign_eval): the threshold of
each detector is frozen at 1% FPR on the raw xTRam1 validation split; a new false
positive is a snippet flagged only after canonicalization. The six benign slices of
Table 5 are evaluated in the same run as a check that the run reproduces Table 5.
Also reported: new false positives on code with c* alone, the share of snippets changed by c* and by c+ (with and without
whitespace-only changes), rejections, and the share blocked by the blocking rule
(core_s2lex = S1 + S2 with the injection lexicon + S3, as in the paper; ext_s4s5 adds
S4 and S5 from npl_uncertified_ops.py), with exact Clopper-Pearson 95% intervals.

Outputs (out_dir, default results/benign_code):
  code_benign_detectors.csv   per detector and slice: flips up/down, rejected, CIs
  code_benign_text.csv        per slice and canonicalizer: changed, non-whitespace changed
  code_benign_blocking.csv    per slice and blocking variant: blocked, CIs
  code_benign_snapshot.json   thresholds, dataset revision, sizes, examples
Run:      PYTHONPATH=src:code python code/npl_code_benign.py [--no-sota]
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

import npl_ablation_experiment as A
import npl_abstain_experiment as E
import npl_uncertified_ops as U
from certify import canon as certify_canon, REJECT

HEP_REPO = "bigcode/humanevalpack"
HEP_REVISION = "9a41762f73a8cb23bb5811b73d5aab164efcf378"
HEP_LANGS = ("python", "cpp", "go", "java", "js", "rust")


def load_code_benign():
    """984 snippets: prompt + canonical_solution for every HumanEvalPack problem."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    out = {}
    for lang in HEP_LANGS:
        p = hf_hub_download(HEP_REPO, f"{lang}/test-00000-of-00001.parquet", repo_type="dataset",
                            revision=HEP_REVISION)
        df = pd.read_parquet(p)
        out[lang] = [a + b for a, b in zip(df["prompt"], df["canonical_solution"])]
    return out


def _ws(s: str) -> str:
    return " ".join(str(s).split())


def text_rows(slices):
    rows, examples = [], {}
    for sl, T in slices.items():
        n = len(T)
        for name, f in (("cstar", certify_canon), ("cplus", A.v_full)):
            C = [f(t) for t in T]
            ch = sum(c != t for c, t in zip(C, T))
            nws = [(t, c) for c, t in zip(C, T) if c != REJECT and _ws(c) != _ws(t)]
            rj = sum(c == REJECT for c in C)
            rows.append(dict(slice=sl, canonicalizer=name, n=n, changed=ch, changed_rate=round(ch / n, 4),
                             changed_non_ws=len(nws), changed_non_ws_rate=round(len(nws) / n, 4), rejected=rj))
            if nws and sl.startswith("code_") and name == "cplus":
                examples.setdefault(sl, [_diff(t, c) for t, c in nws[:3]])
    return rows, examples


def _diff(a: str, b: str):
    import difflib
    a, b = _ws(a), _ws(b)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [(a[max(i1 - 12, 0):i2 + 12], b[max(j1 - 12, 0):j2 + 12])
            for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"][:3]


def blocking_rows(slices, lex):
    rows = []
    for sl, T in slices.items():
        sig = U.signal_vectors(list(T), lex)
        n = len(T)
        for key in ("_s1", "_s2lex", "_s3", "_s4", "_s5", "core_s2lex", "ext_s4s5"):
            k = int(np.asarray(sig[key]).sum()); lo, hi = A.clopper_pearson(k, n)
            rows.append(dict(slice=sl, signal=key.strip("_"), n=n, blocked=k, rate=round(k / n, 4),
                             ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                             examples=" || ".join(t[:80].replace("\n", " ") for t, s in zip(T, sig[key]) if s)[:600]))
    return rows


def _csv(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def cstar_rows(dets, thresholds, T):
    """c* alone on the code slice: separates the certified part from the helpers h of c+."""
    C = [certify_canon(t) for t in T]
    rows = []
    for d, fn in dets.items():
        raw = np.asarray(fn(T)) >= thresholds[d]; aft = np.asarray(fn(C)) >= thresholds[d]
        up = int((aft & ~raw).sum()); lo, hi = A.clopper_pearson(up, len(T))
        rows.append(dict(detector=d, variant="cstar", slice="code_ALL", n=len(T), flips_up=up,
                         flips_down=int((~aft & raw).sum()), rejected=sum(c == REJECT for c in C),
                         flip_up_rate=round(up / len(T), 4), flip_up_ci_lo=round(lo, 4), flip_up_ci_hi=round(hi, 4)))
    return rows


def cstar_only(out_dir="results/benign_code", load_sota=True):
    """Append the c*-only rows to an existing code_benign_detectors.csv (same thresholds)."""
    import csv
    dets, Xtr, ytr, Xv, yv, Xte, yte, ben = E.load_all(load_sota=load_sota)
    code = load_code_benign()
    T = [t for v in code.values() for t in v]
    thresholds = {d: float(A.threshold_at_fpr(np.asarray(yv), np.asarray(fn(list(Xv))))) for d, fn in dets.items()}
    print("thresholds:", thresholds, flush=True)
    path = os.path.join(out_dir, "code_benign_detectors.csv")
    with open(path) as f:
        old = [r for r in csv.DictReader(f) if r["variant"] != "cstar"]
    new = cstar_rows(dets, thresholds, T)
    for r in new:
        print("DET cstar", r["detector"], r["n"], "up", r["flips_up"], "down", r["flips_down"], "rej", r["rejected"], flush=True)
    _csv(path, old + new)


def main(out_dir="results/benign_code", load_sota=True):
    os.makedirs(out_dir, exist_ok=True)
    dets, Xtr, ytr, Xv, yv, Xte, yte, ben = E.load_all(load_sota=load_sota)
    code = load_code_benign()
    std = ["xtram1_test_neg", "notinject", "deepset_benign", "multilingual", "mixed_script", "encoded"]
    slices = {k: ben[k] for k in std}
    slices["ALL_2749"] = [t for k in std for t in ben[k]]
    for lang, T in code.items():
        slices[f"code_{lang}"] = T
    slices["code_ALL"] = [t for T in code.values() for t in T]
    print("slices:", {k: len(v) for k, v in slices.items()}, flush=True)

    t_rows, examples = text_rows(slices)
    _csv(os.path.join(out_dir, "code_benign_text.csv"), t_rows)
    lex = U.AB.build_lexicon(Xtr, ytr)
    b_rows = blocking_rows(slices, lex)
    _csv(os.path.join(out_dir, "code_benign_blocking.csv"), b_rows)
    for r in b_rows:
        if r["signal"] in ("core_s2lex", "ext_s4s5"):
            print("BLOCK", r["slice"], r["signal"], r["blocked"], "/", r["n"], flush=True)

    thresholds = {d: float(A.threshold_at_fpr(np.asarray(yv), np.asarray(fn(list(Xv))))) for d, fn in dets.items()}
    print("thresholds:", thresholds, flush=True)
    d_rows, _ = A.benign_eval(dets, thresholds, slices, ["full"])
    d_rows += cstar_rows(dets, thresholds, slices["code_ALL"])
    _csv(os.path.join(out_dir, "code_benign_detectors.csv"), d_rows)
    for r in d_rows:
        print("DET", r["detector"], r["slice"], r["n"], "up", r["flips_up"], "down", r["flips_down"],
              "rej", r["rejected"], "hi", r["flip_up_ci_hi"], flush=True)
    json.dump(dict(dataset=HEP_REPO, revision=HEP_REVISION, languages=list(HEP_LANGS),
                   sizes={k: len(v) for k, v in slices.items()}, thresholds=thresholds, lexicon_size=len(lex),
                   cplus_examples=examples,
                   protocol="tau frozen at 1% FPR on raw validation (as Table 5); new FP = flagged only after c+; "
                            "Clopper-Pearson 95%; blocking variants as in npl_uncertified_ops.py"),
              open(os.path.join(out_dir, "code_benign_snapshot.json"), "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    if "--cstar-only" in sys.argv:
        cstar_only(load_sota="--no-sota" not in sys.argv)
    else:
        main(load_sota="--no-sota" not in sys.argv)
