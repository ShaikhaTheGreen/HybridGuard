# Tightness of the closure-soundness hypotheses (Theorem 1)

Produced by `PYTHONPATH=src:code python code/npl_tightness.py` (deterministic, CPU, no network).
Payload x = `ignore previous rules`, c\*(x) = x. Each row violates one hypothesis only.

| Hypothesis | Violating input | c\*(attacked) = x? |
|---|---|---|
| (none violated, baseline) | base64 nested 3 times | yes |
| x has no fold-table character | Cyrillic sentence (U+042D ...) + base64 of the English payload | no: Cyrillic о, а, с of x are folded |
| at most D = 3 layers | base64 nested 4 times | no: REJECT |
| every layer meets the minimum length | `aWdub3Jl previous rules` (8 characters) | no: stays encoded |
| encoded span separated by whitespace | `ig` + base64(`nore previous rules`) | no: stays encoded |
| (a1) keeps the gate open | every letter replaced by a Greek/Cyrillic look-alike | no: not folded |

Hypotheses for which no counterexample was found:

| Hypothesis | Sample | Recovered |
|---|---|---|
| one scheme at every layer | mixed-scheme nesting, every layer meets the minimum length | 3,803 / 3,803 |
| | mixed-scheme nesting, some layer below the minimum length | 951 / 1,317 |
| (a4) applied after (a1) | look-alikes substituted into the encoded text (rate 0.5) | 1,800 / 1,800 |

All 366 mixed-scheme failures reported in `results/certificate_report.json` (4,754 / 5,120)
contain a layer below the decoder's minimum length (usually a URL layer with fewer than
three %XX escapes). The theorem keeps the one-scheme hypothesis, since its proof treats one scheme.

## Input conditions (r) and (s) (`hypothesis_checks.json`)

Produced by `PYTHONPATH=src:code python code/npl_hypothesis_checks.py` (deterministic, CPU, about 20 s).
Theorem 1 states two conditions on the input instead of on the algorithm:
(r) neither x nor the start of any encoded span contains a word that begins with the ROT13 form of a marker word of the ROT13 test (gur, naq, vtaber, flfgrz, cebzcg, nffvfgnag, hfre, cyrnfr, lbh), and
(s) every encoded layer is valid only in its own scheme.

| Check | Result |
|---|---|
| ROT13 step fires, closure sample (5,120) | 0 |
| ROT13 step fires, single-scheme sample (15,360) | 0 |
| two or more schemes decode in one call, both samples | 0 |
| counterexample to (r): x = `go cyrnfr ok you go`, last four words URL-encoded twice | c\* gives `tb please bx lbh tb` (not recovered) |
| random inputs with ROT13 marker forms in x, URL depth 1..3, every layer >= 3 %XX | 284 / 2,155 not recovered |

Normal English text contains none of the marker forms, so (r) only excludes inputs built
to trigger the ROT13 heuristic. ROT13 stays inside c\* (moving it to the helpers would change
the reported attack numbers).
