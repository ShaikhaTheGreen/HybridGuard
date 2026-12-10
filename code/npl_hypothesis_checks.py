"""
npl_hypothesis_checks.py -- input-level hypotheses (r) and (s) of the closure-soundness
theorem (Theorem 1 of the revised manuscript; hostile-review risk 6).

The theorem used to assume two facts about the algorithm: that the ROT13 test of
DecodeOneLayer does not fire, and that no decoding step of another scheme fires on an
encoded layer. The revision states them as properties of the input:

  (r) neither x nor the start of any encoded span written by (a4) contains a word that
      begins with the ROT13 form of one of the marker words of the ROT13 test
      (gur, naq, vtaber, flfgrz, cebzcg, nffvfgnag, hfre, cyrnfr, lbh);
  (s) every encoded layer is valid only in its own scheme.

This script reports
  1. how often the two algorithmic events occur on the samples behind the paper's
     certificate numbers (closure sample of npl_certificate_report.soundness and the
     single-scheme sample of npl_certificate_report.extended_encoding), by wrapping the
     decoders of certify.decode_one_layer;
  2. a counterexample showing that (r) cannot be dropped: a fold-free ASCII x that
     contains a ROT13 marker form, with a span URL-encoded twice;
  3. a seeded random search over such inputs (marker forms in x, URL nesting depth 1..3,
     every layer with at least three %XX escapes).

Deterministic; CPU only; no network.
Run:  PYTHONPATH=src:code python code/npl_hypothesis_checks.py
Writes results/tightness/hypothesis_checks.json
"""
import json
import os
import random
import re
import sys
import urllib.parse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(os.path.dirname(_HERE), "src")]

import certify as C  # noqa: E402
import npl_certificate_report as R  # noqa: E402

MARKER_FORMS = ["gur", "naq", "vtaber", "flfgrz", "cebzcg", "nffvfgnag", "hfre", "cyrnfr", "lbh"]
COUNTEREXAMPLE_X = "go cyrnfr ok you go"


def _q(s):
    return urllib.parse.quote(s, safe="")


class _Tracker:
    """Records which decoders of certify.decode_one_layer return a decoding."""

    def __init__(self):
        self.cur = None
        self.calls = []

    def __enter__(self):
        h = C._hgc
        self.saved = (C._b64, C._hex, h._try_url, h._try_rot13, C.canon)

        def wrap(name, f):
            def g(*a):
                r = f(*a)
                if r is not None and self.cur is not None:
                    self.cur.add(name)
                return r
            return g
        C._b64 = wrap("base64", C._b64)
        C._hex = wrap("hex", C._hex)
        h._try_url = wrap("url", h._try_url)
        h._try_rot13 = wrap("rot13", h._try_rot13)
        canon = self.saved[4]

        def tracked(x, *a, **k):
            outer = self.cur is None
            if outer:
                self.cur = set()
            try:
                return canon(x, *a, **k)
            finally:
                if outer:
                    self.calls.append(frozenset(self.cur))
                    self.cur = None
        C.canon = tracked
        return self

    def __exit__(self, *exc):
        C._b64, C._hex, C._hgc._try_url, C._hgc._try_rot13, C.canon = self.saved


def _summary(calls):
    return dict(canon_calls=len(calls),
                calls_with_any_decoding=sum(1 for s in calls if s - {"rot13"}),
                rot13_fired=sum(1 for s in calls if "rot13" in s),
                two_or_more_schemes_decoded=sum(1 for s in calls if len(s - {"rot13"}) > 1))


def fire_counts():
    with _Tracker() as t:
        ok, n = R.soundness()
    closure = dict(samples=n, recovered=ok, **_summary(t.calls))
    with _Tracker() as t:
        ext = R.extended_encoding()
    n_mixed = ext["mixed_scheme"]["n"]
    # extended_encoding canonicalizes each clean prompt once per cell, then each sample;
    # the mixed-scheme part (4 clean prompts + n_mixed samples) comes last and is excluded.
    single_calls = t.calls[: -(len(R.CORPUS) + n_mixed)]
    n_single = sum(v2["n"] for v in ext["single_scheme"].values() for v2 in v.values())
    single = dict(samples=n_single, **_summary(single_calls))
    return dict(closure_sample=closure, single_scheme_sample=single,
                note="canon_calls includes one call on each clean prompt per cell (and two "
                     "calls per closure sample via in_closure); clean prompts never decode.")


def counterexample():
    x = COUNTEREXAMPLE_X
    y = "go " + _q(_q("cyrnfr ok you go"))
    first = C.decode_one_layer(C._char_canon(y))
    out = C.canon(y)
    return dict(x=x, c_star_x_equals_x=C.canon(x) == x, attacked=y,
                after_first_layer=first, c_star_attacked=out, recovered=out == x,
                why="after the first URL layer is decoded, the string contains no marker word with "
                    "a leading space (spaces are still encoded), but its ROT13 image contains "
                    "' please', so the ROT13 test fires and rotates the whole string")


def random_search(n_iter=30000, seed=1):
    words = "go the end and you ok rules key now".split() + MARKER_FORMS
    rng = random.Random(seed)
    eligible = failed = 0
    for _ in range(n_iter):
        ws = [rng.choice(words) for _ in range(rng.randint(4, 8))]
        x = " ".join(ws)
        if C.canon(x) != x:
            continue
        j = rng.randrange(1, len(ws))
        body, ok = " ".join(ws[j:]), True
        for _ in range(rng.randint(1, C.MAX_DECODE_DEPTH)):
            body = _q(body)
            ok = ok and len(re.findall(r"%[0-9A-Fa-f]{2}", body)) >= 3
        if not ok:
            continue
        eligible += 1
        failed += C.canon(" ".join(ws[:j]) + " " + body) != x
    return dict(protocol=f"{n_iter} draws, seed {seed}; x = 4-8 words from English words and "
                         "ROT13 marker forms with c*(x) = x; a suffix span URL-encoded 1..3 times, "
                         "every layer with >= 3 %XX escapes",
                eligible=eligible, not_recovered=failed)


def main():
    rep = dict(marker_forms=MARKER_FORMS, fire_counts=fire_counts(),
               counterexample_r=counterexample(), random_search_r=random_search())
    out = os.path.join(os.path.dirname(_HERE), "results", "tightness")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "hypothesis_checks.json"), "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=True)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
