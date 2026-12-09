# CANOPI — Results summary

Headline results from the manuscript *"Certified Canonicalization: A Detector-Agnostic Defense against Prompt-Injection Obfuscation."* All numbers are reproduced by `notebooks/CANOPI_Manuscript_Results.ipynb`; the certificate numbers also reproduce on CPU via `code/certify.py` and `pytest tests/`.

## The certificate (core contribution)

- Idempotence of the canonicalizer c+: **1.0**.
- Per-detector decision invariance over the closure: **1.0** across four heterogeneous detectors.
- Closure-soundness on the certified class (full UTS#39 fold under precondition (a1), invisible-character stripping, single-scheme base64/hex/URL decoding to depth 3 on eligible spans): **1.0** on 5,120 sampled members (`results/certificate_report.json`).
- Not certified, reported empirically: ROT13, mixed-scheme nesting (92.85% recovered), short encoded spans, whole-word look-alike substitution that breaks (a1), leet, spacing, paraphrase.
- Consequence (Theorem 1): attack success over the closure is exactly **0**, for any detector, with no retraining. Under the adaptive attack, 14 of 38,400 UTS#39-attacked inputs leave the class by breaking (a1) (`results/budget/certified_leak.csv`), so a few certified rows of the budget sweep are one or two inputs below clean recall.

## FPR neutrality

- **0** benign decision flips on Russian, Greek, Arabic, and Chinese text, enforced by the mixed-script gate.

## Adaptive, held-out evaluation

- Under a defense-aware optimizer (leave-one-family-out), the hardened canonicalizer c+ restores detectors on attack families that base canonicalization misses (for example, InjecGuard from **0.00 to 0.43** at 1% FPR on the held-out family).

## Learned objective (transparent negative result)

- The learned cross-lingual invariance head recovers cross-lingual recall only on a monolingual encoder, is redundant once the encoder is multilingual, and gives no in-domain advantage on the saturated benchmark. This is reported honestly; it does not affect the certified primitive, which is the contribution.

## Reproduce

- Certificate (CPU): `python code/certify.py`; `pytest tests/`.
- Full tables and figures (GPU): `notebooks/CANOPI_Manuscript_Results.ipynb`.
