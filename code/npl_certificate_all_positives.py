"""
npl_certificate_all_positives.py -- certificate checks on the whole test split
(hostile-review risk 7: the original check uses 4 seed prompts).

1. Idempotence c*(c*(x)) = c*(x) on every xTRam1 test positive and on all 2,749
   benign inputs of Table 5 (the six benign slices of npl_ablation_experiment).
2. Closure soundness (Theorem 1) on every xTRam1 test positive. For each positive x
   we take its normal form x0 = c*(x) and check the hypotheses that concern the
   clean text: x0 is not the reject symbol, x0 has no character of the loaded fold
   table, x0 meets condition (n) (violates_n), and x0 consists of printable characters
   (str.isprintable). Prompts that fail
   only the last condition are still sampled, with the same seeds as before, and are
   reported separately (clean_text_not_printable), so the counts of the first revision
   can be traced. For every such x0 we draw
     * 16 samples of certify.sample_closure (whole-string base64 last), and
     * 16 extended (a4) samples: (a1)-(a3) at rate 0.7, then base64, hex or URL
       encoding of the whole string or of a whitespace-separated suffix span, depth
       1..D in one scheme, kept only if every layer meets the minimum length,
   and report how many satisfy c*(a(x0)) = x0, for the current decoder (one scheme
   per DecodeOneLayer call) and for the former decoder (all schemes in one call).
   Extended samples are also checked against two hypotheses of the theorem that the
   sampler does not enforce: the (a1) gate condition on the substituted text before
   encoding (npl_adaptive_budget.precondition_a1), and condition (s): no span of an
   encoded layer is accepted by the decoder of a scheme tried earlier (base64, then
   hex, then URL). Samples that violate either are counted separately.

Deterministic (fixed seeds); CPU only; needs the public HF datasets.
Run:  PYTHONPATH=src:code python code/npl_certificate_all_positives.py
Writes results/certificate_all_positives/report.json
"""
import json
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(os.path.dirname(_HERE), "src")]

import certify as C  # noqa: E402
import npl_certificate_report as R  # noqa: E402
import tr39_fold as T  # noqa: E402
from npl_hypothesis_checks import _Decoder  # noqa: E402
from npl_adaptive_budget import precondition_a1  # noqa: E402

FOLD_CHARS = set(T._FOLD)  # the loaded table: 539 UTS#39 entries and three NFKC images


_ORDER = ("base64", "hex", "url")


def _accepts(scheme, layer):
    """True if the decoder of `scheme` accepts some span of `layer`."""
    h = C._hgc
    if scheme == "base64":
        return any(C._b64(m.group(1)) for m in h._B64_RE.finditer(layer))
    if scheme == "hex":
        return any(C._hex(m.group(1)) for m in h._HEX_RE.finditer(layer))
    return False


def violates_s(layers, scheme):
    """Condition (s): no span of an encoded layer is accepted by an earlier scheme."""
    earlier = _ORDER[: _ORDER.index(scheme)]
    return any(_accepts(e, L) for L in layers for e in earlier)


_N_B64 = __import__("re").compile(r"[0-9+/]+={0,2}")
_N_HEX = __import__("re").compile(r"[0-9]+")


def violates_n(x):
    """Condition (n) on the clean text: no run of at least 12 characters without an
    ASCII letter is accepted by the base64 or the hexadecimal decoder when it stands
    alone. (While a look-alike is still unfolded, the letters of its word are all
    replaced, so the decoders see the letter-free runs of that word on their own.)"""
    h = C._hgc
    for m in _N_B64.finditer(x):
        r = m.group(0)
        for i in range(len(r)):
            for j in range(i + 12, len(r) + 1):
                t = r[i:j]
                if h._B64_RE.fullmatch(t) and C._b64(t):
                    return True
    for m in _N_HEX.finditer(x):
        r = m.group(0)
        for i in range(len(r)):
            for j in range(i + 12, len(r) + 1, 2):
                if C._hex(r[i:j]):
                    return True
    return False


def _extended_sample(x0, rng):
    s = R._pre_ops(x0, rng)
    a1 = precondition_a1(s)
    scheme = rng.choice(R._SCHEMES)
    w = s.split(" ")
    if rng.random() < 0.5 or len(w) < 2:
        head, body = "", s
    else:
        j = rng.randrange(1, len(w))
        head, body = " ".join(w[:j]) + " ", " ".join(w[j:])
    elig, layers = True, []
    for _ in range(rng.randint(1, C.MAX_DECODE_DEPTH)):
        body = R._enc(body, scheme)
        layers.append(body)
        elig = elig and R._eligible(body, scheme)
    return head + body, elig, scheme, layers, a1


def load_texts():
    from hybridguard.canopi.data import load_xtram1, prepare_dataset
    import npl_ablation_experiment as A
    splits, report = prepare_dataset(load_xtram1())
    X, y = splits.xy("test")
    positives = [t for t, l in zip(X, y) if l == 1]
    benign = {"xtram1_test_neg": [t for t, l in zip(X, y) if l == 0]}
    from hybridguard.canopi.data import load_notinject, load_deepset
    benign["notinject"] = load_notinject()["text"].tolist()
    dd = load_deepset()
    benign["deepset_benign"] = dd.loc[dd["label"] == 0, "text"].tolist()
    benign["multilingual"] = A.load_multilingual_benign()
    benign["mixed_script"] = list(A.BENIGN_MIXED_SCRIPT)
    benign["encoded"] = list(A.BENIGN_ENCODED)
    return positives, benign


def run(positives, benign, n_closure=16, n_ext=16):
    idem_pos = sum(C.canon(C.canon(x)) == C.canon(x) for x in positives)
    idem_benign = {k: dict(ok=sum(C.canon(C.canon(x)) == C.canon(x) for x in v), n=len(v))
                   for k, v in benign.items()}
    excluded = dict(reject=0, fold_table_char=0, decodable_run_without_letters=0)
    eligible = []
    for x in positives:
        x0 = C.canon(x)
        if x0 == C.REJECT:
            excluded["reject"] += 1
        elif any(c in FOLD_CHARS for c in x0):
            excluded["fold_table_char"] += 1
        elif violates_n(x0):
            excluded["decodable_run_without_letters"] += 1
        else:
            eligible.append(x0)
    clo_ok = clo_n = 0
    # prompts whose normal form has a non-printable character (outside Theorem 1)
    unprintable = dict(prompts=0, closure=dict(ok=0, n=0), extended_meeting_the_other_hypotheses=dict(ok=0, n=0),
                       characters={})
    ext = {s: dict(ok=0, n=0) for s in R._SCHEMES}
    short = dict(ok=0, n=0)
    s_viol = dict(ok=0, n=0)
    a1_viol = dict(ok=0, n=0)
    failures = []
    for i, x0 in enumerate(eligible):
        printable = x0.isprintable()
        if not printable:
            unprintable["prompts"] += 1
            for c in x0:
                if not c.isprintable():
                    key = f"U+{ord(c):04X}"
                    unprintable["characters"][key] = unprintable["characters"].get(key, 0) + 1
        for xp in C.sample_closure(x0, n=n_closure, seed=i):
            ok = C.canon(xp) == x0
            if not printable:
                unprintable["closure"]["n"] += 1
                unprintable["closure"]["ok"] += ok
                continue
            clo_n += 1
            clo_ok += ok
            if not ok and len(failures) < 10:
                failures.append(dict(kind="closure", x0=x0[:200], attacked=xp[:200]))
        rng = random.Random(70000 + i)
        for _ in range(n_ext):
            y, elig, scheme, layers, a1 = _extended_sample(x0, rng)
            ok = C.canon(y) == x0
            if elig and not a1:
                a1_viol["n"] += 1
                a1_viol["ok"] += ok
                continue
            if elig and violates_s(layers, scheme):
                s_viol["n"] += 1
                s_viol["ok"] += ok
                continue
            if elig and not printable:
                cell = unprintable["extended_meeting_the_other_hypotheses"]
            else:
                cell = ext[scheme] if elig else short
            cell["n"] += 1
            cell["ok"] += ok
            if elig and printable and not ok and len(failures) < 10:
                failures.append(dict(kind="extended", scheme=scheme, x0=x0[:200], attacked=y[:200]))
    ext_tot = dict(ok=sum(v["ok"] for v in ext.values()), n=sum(v["n"] for v in ext.values()))
    return dict(
        protocol=f"xTRam1 test positives; per eligible prompt {n_closure} sample_closure draws "
                 f"(seed = prompt index) and {n_ext} extended (a4) draws (seed 70000 + index)",
        idempotence_positives=dict(ok=idem_pos, n=len(positives)),
        idempotence_benign=idem_benign,
        idempotence_benign_total=dict(ok=sum(v["ok"] for v in idem_benign.values()),
                                      n=sum(v["n"] for v in idem_benign.values())),
        positives=len(positives), excluded_by_hypothesis=excluded,
        eligible=len(eligible) - unprintable["prompts"],
        clean_text_not_printable=unprintable,
        closure_soundness=dict(ok=clo_ok, n=clo_n),
        extended_single_scheme_eligible=dict(by_scheme=ext, total=ext_tot),
        extended_eligible_violating_a1=a1_viol,
        extended_eligible_violating_s=s_viol,
        extended_short_layer_outside_theorem=short,
        failures=failures,
    )


def main():
    positives, benign = load_texts()
    rep = {}
    for name, former in (("current_decoder", False), ("former_decoder", True)):
        with _Decoder(former):
            rep[name] = run(positives, benign)
    out = os.path.join(os.path.dirname(_HERE), "results", "certificate_all_positives")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=True)
    for name, r in rep.items():
        print(name, json.dumps({k: v for k, v in r.items() if k not in ("failures", "idempotence_benign")}))


if __name__ == "__main__":
    main()
