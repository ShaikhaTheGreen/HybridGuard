# CANOPI: results summary

Headline results of the revised manuscript *"Certified Canonicalization: A Detector-Agnostic Defense against Prompt-Injection Obfuscation."* The certificate numbers reproduce on CPU with `PYTHONPATH=src:code python code/npl_certificate_report.py` (writes `results/certificate_report.json`) and `pytest tests/`. The other numbers are in `results/` with a README per folder.

## What is guaranteed, and under which conditions

- **Proposition 1 (decision invariance) is conditional.** For any detector placed after the certified canonicalizer c\*, an obfuscation inside the canonical closure cannot turn a detected input into a missed one. It says nothing about inputs that the detector misses before obfuscation.
- **Theorem 1 (closure soundness)** proves that an independently specified attack class lies inside the closure. The class covers UTS #39 confusable substitution under precondition (a1), invisible and Tag characters, compatibility forms, and base64, hex or URL encoding nested up to D = 3 layers in one scheme. The theorem needs the clean text to be printable, to contain no character of the fold table (for example, printable ASCII text), and to meet condition (n): no run of at least 12 characters without an ASCII letter that the base64 or hex decoder accepts. (a2) covers U+00AD, U+180E, U+200B to U+200F, U+2060, U+FEFF, the Tag block and both variation-selector blocks. (a3) is any single character that NFKC maps to an ASCII character. (a4) uses padded single-line base64, hex without prefix or separator, or URL encoding that escapes at least every character other than ASCII letters, digits and `_ - . /`, with one scheme in the whole composition.
- **Tightness (results/tightness/).** Violating any one of ten hypotheses of Theorem 1 breaks recovery: fold-free clean text, printable clean text, condition (n), depth, minimum length, whitespace-separated span, the form of the encoding, one scheme in the whole composition, the (a1) gate condition, and condition (s). The first revision listed six of them. The rows for printable text, (n), the form of the encoding and one scheme are in `results/composition/composition_checks.json` (`boundary_inputs`). No counterexample was found for the encoding-last hypothesis, and mixed-scheme nesting on a single span with every layer at the minimum length is recovered 3,803/3,803, and all 366 mixed-scheme failures have a short layer.
- **One scheme per decoding step (results/tightness/hypothesis_checks.json, results/certificate_all_positives/).** `decode_one_layer` returns after the first scheme that decodes, so ROT13 is tried only once every layer is peeled and Theorem 1 needs no ROT13 assumption. The remaining input condition is (s): no span of an encoded layer is accepted by the decoder of a scheme tried earlier (base64, then hex, then URL). The former decoder ran all schemes in one call, which hex-decoded runs such as `772B772E772F` inside a freshly decoded base64 layer of full-width text (45 of 9,664 closure samples on the test positives) and let ROT13 fire on a half-decoded URL layer. The fix changes no number reported elsewhere: `certificate_report.json` and `tightness.json` are byte-identical, and c+ gives the same output on all 2,749 benign inputs, all 604 test positives, and all 883,200 candidates of the attack harnesses (`results/certificate_all_positives/decoder_equivalence.json`).
- **Outside the class there is no certificate.** That covers fully substituted single-script words, look-alikes outside the table, deeper nesting (rejected), short or mixed-scheme encodings, ROT13, leet, spacing and paraphrase. These are evaluated empirically.

## Certificate checks (`results/certificate_report.json`)

- Idempotence and closure soundness: 5,120 of 5,120 sampled obfuscations.
- All test positives (`results/certificate_all_positives/report.json`): idempotence on 604 of 604 xTRam1 test positives and 2,749 of 2,749 benign inputs. 602 of the 604 positives consist of printable characters (two contain the control character U+009D), none contains a fold-table character, and none violates (n). Closure soundness on 9,632 of 9,632 closure samples (16 per positive) and on 6,839 of 6,839 extended single-scheme samples that meet every hypothesis. The 32 closure samples and 21 extended samples of the two other prompts are recovered as well (the first revision counted them: 9,664 and 6,860). Of the extended samples that the sampler draws outside the hypotheses, 2,694 of 2,695 that violate the (a1) gate condition are still recovered, and the single sample that violates (s) (a base64-valid run between the %XX escapes of a URL layer) is not.
- Extended (a4) check, one scheme:
  - All 7,680 whole-string samples are recovered.
  - All 7,309 spans that meet the decoder's minimum lengths are recovered.
  - Mixed schemes across layers, which are outside the lemma: 4,754 of 5,120 recovered.
- Non-Latin context: an English payload encoded after a sentence in another script.
  - Arabic, Chinese, Japanese, Hindi and Thai contexts contain no fold-table characters and meet the hypothesis: 4,911 of 4,911 recovered.
  - Cyrillic or Greek contexts do not meet it: 90 of 443 recovered. This shows why the hypothesis is needed.
  - With all four payloads (`results/tightness/context_check.json`), the three that are not changed by the context reach c\*(x) in 1,452 of 1,452 samples. The 353 unrecovered samples all use the benign weather payload, and only its context is folded.

- Interactions among folding, normalization and decoding (`results/composition/composition_checks.json`, second-round comments on Theorem 1 and Lemma 1):
  - Finite facts (F1) to (F3) about the loaded table and NFKC hold over all 1,112,064 code points and over every pair of a table entry and a code point, for the Unicode data of Python 3.10 to 3.14 (Unicode 13.0, 14.0, 15.0, 15.1, 16.0, `finite_facts_by_unicode_version.json`).
  - Pass bound of Lemma 1: at most three character passes change a string (maximum 3 over 840,000 strings of a seeded search that tries to maximise the number, maximum 2 over 4,448,256 strings that place every code point in four contexts). The limit of four passes in `certify._char_canon` is never binding. The string U+0430, space, U+1D768, `b` needs all three.
  - Interleaved compositions: 26,896 of 40,000 samples meet every hypothesis and all are recovered, including 15,568 in which (a2) or (a3) follows an encoding.
  - Two gaps of the first revision are corrected in `certify.py`: variation selectors 17 to 256 are removed, and Unicode space separators count as printable in the decoder's readability test. The corrected c+ gives the same output on all 883,200 attack candidates, the 3,353 test positives and benign inputs, the 984 code snippets, and 9,160 further inputs (xTRam1 training and validation splits, the whole deepset corpus, JailbreakBench, and the Arabic, Spanish and romanized-Arabic sets), see `revision2_equivalence.json`. The score-guided attacker was not replayed (its edits are ASCII only and add no encoding layer).
  - Three kinds of input are excluded by the precise statement of the class instead: clean text with unprintable characters, encodings in another form (for example base64 without padding, hex with a prefix, URL encoding that leaves `~` unescaped), and clean text that violates (n). Two schemes on separate spans can exceed the depth bound and are rejected.

## Benign cost and runtime

- On 2,749 benign inputs in six slices, canonicalization adds one new false positive per detector (95% upper bound 0.2%). This is measured, not guaranteed.
- The mixed-script gate never folds single-script non-Latin text. Other steps (whitespace, compatibility forms) can still change it.
- Canonicalization takes 0.85 ms per prompt.
- Source code (`results/benign_code/`): 984 HumanEvalPack snippets in six languages. c+ adds 0, 2 and 0 new false positives for B1, B2 and B3 (both B2 cases come from the de-leet helper), c\* alone adds none, and nothing is rejected or blocked.
- Template overlap (`results/cluster_split/`): with group-aware splits, B1's recall at 1% FPR is 0.989 to 0.992 against 0.993 for a random split.

## Adaptive evaluation

- The attacker is a defense-aware random search with up to eight times the base budget.
- On the certified families, every detector stays within 0.01 of its clean recall.
- Outside the class, the paper reports the worst case the search found, which includes composed attacks.
- `results/family_grid/` collects the worst recall per family and detector (random search at 8x and score-guided attacker) into one table, Figure 3 of the paper.
- Two attacks outside the original operator set (`results/uncertified/`): whole-word look-alike substitution,
  optionally padded with genuine Cyrillic letters, and per-word base64 or hex. The padded variant evades the
  blocking rule S1-S3 (B3 recall 0.00 at 8x). The opt-in signals S4 and S5 in `code/abstain.py` restore B3 to
  0.34 (clean 0.41) and block 1 more of 2,749 benign inputs. They are heuristics, not guarantees.

## Learned head

- A learned cross-lingual invariance head adds no reliable gain over a multilingual encoder. It is reported as a negative result and is not part of the certified primitive.
- Appendix Tables A.6 and A.7: per-seed sources in results/in_domain and results/crosslingual, recomputed by code/npl_appendix_tables.py.
