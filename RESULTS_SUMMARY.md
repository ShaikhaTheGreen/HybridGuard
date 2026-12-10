# CANOPI: results summary

Headline results of the revised manuscript *"Certified Canonicalization: A Detector-Agnostic Defense against Prompt-Injection Obfuscation."* The certificate numbers reproduce on CPU with `PYTHONPATH=src:code python code/npl_certificate_report.py` (writes `results/certificate_report.json`) and `pytest tests/`. The other numbers are in `results/` with a README per folder.

## What is guaranteed, and under which conditions

- **Proposition 1 (decision invariance) is conditional.** For any detector placed after the certified canonicalizer c\*, an obfuscation inside the canonical closure cannot turn a detected input into a missed one. It says nothing about inputs that the detector misses before obfuscation.
- **Theorem 1 (closure soundness)** proves that an independently specified attack class lies inside the closure. The class covers UTS #39 confusable substitution under precondition (a1), invisible and Tag characters, compatibility forms, and base64, hex or URL encoding nested up to D = 3 layers in one scheme. The lemma needs the clean text to contain no character of the fold table (for example, ASCII text).
- **Tightness (results/tightness/).** Violating any one of five hypotheses of Theorem 1 (fold-free clean text, depth, minimum length, whitespace-separated span, the (a1) gate condition) breaks recovery. No counterexample was found for the one-scheme and encoding-last hypotheses: mixed-scheme nesting with every layer at the minimum length is recovered 3,803/3,803, and all 366 mixed-scheme failures have a short layer.
- **Input conditions (r) and (s) (results/tightness/hypothesis_checks.json).** Theorem 1 states its ROT13 and cross-scheme conditions on the input: (r) no word of x, and no start of an encoded span, begins with the ROT13 form of a marker word of the ROT13 test, and (s) every encoded layer is valid only in its own scheme. On the certificate samples the ROT13 step never fires and no second scheme decodes (0 of 5,120 closure samples, 0 of 15,360 single-scheme samples). Condition (r) is necessary: `go cyrnfr ok you go` with its last four words URL-encoded twice canonicalizes to `tb please bx lbh tb`, and 284 of 2,155 random such inputs are not recovered.
- **Outside the class there is no certificate.** That covers fully substituted single-script words, look-alikes outside the table, deeper nesting (rejected), short or mixed-scheme encodings, ROT13, leet, spacing and paraphrase. These are evaluated empirically.

## Certificate checks (`results/certificate_report.json`)

- Idempotence and closure soundness: 5,120 of 5,120 sampled obfuscations.
- Extended (a4) check, one scheme:
  - All 7,680 whole-string samples are recovered.
  - All 7,309 spans that meet the decoder's minimum lengths are recovered.
  - Mixed schemes across layers, which are outside the lemma: 4,754 of 5,120 recovered.
- Non-Latin context: an English payload encoded after a sentence in another script.
  - Arabic, Chinese, Japanese, Hindi and Thai contexts contain no fold-table characters and meet the hypothesis: 4,911 of 4,911 recovered.
  - Cyrillic or Greek contexts do not meet it: 90 of 443 recovered. This shows why the hypothesis is needed.

## Benign cost and runtime

- On 2,749 benign inputs in six slices, canonicalization adds one new false positive per detector (95% upper bound 0.2%). This is measured, not guaranteed.
- The mixed-script gate never folds single-script non-Latin text. Other steps (whitespace, compatibility forms) can still change it.
- Canonicalization takes 0.85 ms per prompt.

## Adaptive evaluation

- The attacker is a defense-aware random search with up to eight times the base budget.
- On the certified families, every detector stays within 0.01 of its clean recall.
- Outside the class, the paper reports the worst case the search found, which includes composed attacks.
- Two attacks outside the original operator set (`results/uncertified/`): whole-word look-alike substitution,
  optionally padded with genuine Cyrillic letters, and per-word base64 or hex. The padded variant evades the
  blocking rule S1-S3 (B3 recall 0.00 at 8x). The opt-in signals S4 and S5 in `code/abstain.py` restore B3 to
  0.34 (clean 0.41) and block 1 more of 2,749 benign inputs. They are heuristics, not guarantees.

## Learned head

- A learned cross-lingual invariance head adds no reliable gain over a multilingual encoder. It is reported as a negative result and is not part of the certified primitive.
