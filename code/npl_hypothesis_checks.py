"""
npl_hypothesis_checks.py -- ROT13 and cross-scheme decoding in the closure-soundness
theorem (Theorem 1 of the revised manuscript; hostile-review risks 6 and 7).

The theorem used to assume two facts about the algorithm: that the ROT13 test of
DecodeOneLayer does not fire, and that no decoding step of another scheme fires on an
encoded layer. Since the decoder now decodes ONE scheme per call (certify.decode_one_layer)
and tries ROT13 only when no other scheme decodes, ROT13 is tried during c*(a(x)) only
after the last layer is peeled, on x itself, where it does not fire. The remaining
input condition is

  (s) no span of an encoded layer is accepted (valid and readable) by the decoder of a
      scheme that is tried earlier (base64, then hex, then URL).

This script reports, for the FORMER decoder (all schemes in one call, then ROT13) and
the CURRENT one (one scheme per call):
  1. how often ROT13 fires and how often two or more schemes decode in one call on the
     samples behind the paper's certificate numbers (closure sample of
     npl_certificate_report.soundness and single-scheme sample of extended_encoding);
  2. an input that made ROT13 fire under the former decoder: a fold-free ASCII x that
     contains a ROT13 marker form (cyrnfr = rot13(please)), with a span URL-encoded twice;
  3. a seeded random search over such inputs (ROT13 marker forms in x, URL depth 1..3,
     every layer with at least three %XX escapes);
  4. an input that violates (s) and is not recovered (current decoder).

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


def former_decode_one_layer(s):
    """The decoder before the one-scheme fix: base64, hex and URL in the same call,
    then the ROT13 test on the result."""
    h = C._hgc
    t = h._B64_RE.sub(lambda m: C._b64(m.group(1)) or m.group(1), s)
    t = h._HEX_RE.sub(lambda m: C._hex(m.group(1)) or m.group(1), t)

    def _url(m):
        span = m.group(0)
        if len(re.findall(r"%[0-9A-Fa-f]{2}", span)) < h._URL_MIN_PCTXX:
            return span
        return h._try_url(span) or span
    t = h._URL_RE.sub(_url, t)
    rot = h._try_rot13(t)
    return rot if rot is not None else t


class _Decoder:
    """Context manager that swaps certify.decode_one_layer for the former decoder."""

    def __init__(self, former):
        self.former = former

    def __enter__(self):
        self.saved = C.decode_one_layer
        if self.former:
            C.decode_one_layer = former_decode_one_layer
        return self

    def __exit__(self, *exc):
        C.decode_one_layer = self.saved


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
    out = {}
    for name, former in (("former_decoder", True), ("current_decoder", False)):
        with _Decoder(former):
            r = C.canon(y)
            out[name] = dict(after_first_call=C.decode_one_layer(C._char_canon(y)),
                             c_star_attacked=r, recovered=r == x)
    return dict(x=x, c_star_x_equals_x=C.canon(x) == x, attacked=y, **out,
                why="the former decoder decoded the outer URL layer and then ran the ROT13 "
                    "test in the same call; the half-decoded string has no marker word with a "
                    "leading space (spaces are still encoded), but its ROT13 image contains "
                    "' please', so the test fired. The current decoder returns after the URL "
                    "step and peels the next layer first.")


def s_example():
    """Condition (s) is necessary: the outer URL layer contains the run 255BQuestion
    between two %XX escapes, which is valid base64 of readable text, and base64 is tried
    before URL."""
    x = "see [Question] now"
    inner = _q("[Question] now")
    y = "see " + _q(inner)
    out = C.canon(y)
    return dict(x=x, c_star_x_equals_x=C.canon(x) == x, attacked=y, c_star_attacked=out,
                recovered=out == x)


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
    rep = dict(marker_forms=MARKER_FORMS)
    for name, former in (("former_decoder", True), ("current_decoder", False)):
        with _Decoder(former):
            rep[name] = dict(fire_counts=fire_counts(), random_search_rot13=random_search())
    rep["rot13_example"] = counterexample()
    rep["s_example"] = s_example()
    out = os.path.join(os.path.dirname(_HERE), "results", "tightness")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "hypothesis_checks.json"), "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=True)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
