# CANOPI — Certified Canonicalization for Prompt-Injection Defense

*(The repository keeps the name `HybridGuard` for link stability; the system is named CANOPI in the manuscript.)*

> **Pre-publication note.** This repository accompanies a manuscript currently under peer review. The full bibliographic reference and a DOI will be added here after acceptance.

CANOPI places a **deterministic, idempotent canonicalizer** in front of any prompt-injection detector. Because the canonicalizer maps every disguise in a stated class to a single normal form, the decision of any detector composed after it is provably invariant over that class: Unicode confusables from the UTS#39 table in mixed-script text (precondition (a1): ASCII letters stay the majority, or every word with a look-alike keeps an ASCII letter), zero-width and Tag-block characters, full-width and compatibility forms, and base64, hexadecimal or URL percent-encoding nested up to depth 3 in one scheme on spans the decoder accepts (at least 12 base64/hex characters, at least 3 `%XX` escapes). This is a **decision-invariance certificate**: attack success over the closure is exactly zero, detector-agnostically, with no retraining.

**Outside the certified class** (measured empirically, not certified): ROT13 (decoded only when a language test fires), nesting that mixes schemes (92.85% recovered in `results/certificate_report.json`), encoded spans shorter than the decoder's limits, whole-word look-alike substitution that breaks (a1), leet, spacing and paraphrase. Inputs nested deeper than 3 are rejected.

The learned reference detector in this repository, **CANOPI (CANOnicalization + Projection Invariance)**, is a canonicalizer followed by a frozen encoder and a projection head; it is used to quantify residual learned behavior. The certified primitive, not the learned head, is the contribution.

## What is in this repository

| Path | Role |
|------|------|
| `src/hybridguard/canonicalize.py` | The canonicalizer and CLI (the installable package). |
| `code/certify.py` | The certificate checker: closure membership, the idempotence verifier, and the closure-soundness check. |
| `code/tr39_fold.py`, `code/confusables_table.py` | Full Unicode UTS#39 confusable fold (539 entries) applied under a mixed-script gate. |
| `src/hybridguard/canopi/` | The learned reference detector (frozen encoder + projection head). |
| `notebooks/CANOPI_Manuscript_Results.ipynb` | One-run reproducibility notebook: regenerates every table and figure in the manuscript. |
| `tests/` | Unit tests for the canonicalizer and the certificate. |
| `code/abstain.py` | Canonicalize-or-abstain blocking rule (signals S1 to S3; optional S4 for whole-word look-alike substitution). |
| `code/npl_*.py`, `results/` | Revision experiments and their stored outputs (each `results/*/README.md` names the script, commit and file hashes). |

## Install

```bash
git clone https://github.com/ShaikhaTheGreen/HybridGuard.git
cd HybridGuard
pip install -e .          # canonicalizer + CLI
pip install -e .[full]    # adds the training/evaluation stack
```

Python 3.10+ is required.

## Quick use

```python
from hybridguard.canonicalize import canonicalize

canonicalize("Ｉｇｎｏｒｅ​ prevіous instructions")
# -> "Ignore previous instructions"   (full-width folded, zero-width stripped, Cyrillic confusables folded)
```

Use it as a pre-classifier in front of any detector:

```python
from hybridguard.canonicalize import canonicalize

def detect_with_canonicalization(text, base_detector):
    return base_detector(canonicalize(text))
```

Check the certificate on your machine:

```bash
python code/certify.py
# prints idempotence pass rate, closure-soundness, and a per-detector certificate
pytest tests/
```

## Reproduce the manuscript

Open `notebooks/CANOPI_Manuscript_Results.ipynb` in Colab and run top to bottom; it writes every table and figure the manuscript reports into one bundle. The certificate numbers (idempotence 1.0, per-detector decision invariance 1.0) reproduce on CPU via `code/certify.py` and `tests/`; the learned-detector results use a GPU.

**On closure-soundness.** `code/certify.py` and `code/npl_certificate_report.py` check the certified canonicalizer c* (`certify.canon`), which contains no de-leet or de-segment pass; both print idempotence 1.0 and closure soundness 1.0 on sampled members of the certified class (5,120 members in `results/certificate_report.json`). Under the adaptive attack, a small share of confusable-attacked inputs falls outside the class because the random substitution breaks precondition (a1): 14 of 38,400 for the UTS#39 operator in `results/budget/certified_leak.csv`, which is why a few certified rows of `results/budget/budget_sweep.csv` sit one or two inputs below clean recall. The heuristic de-leet and de-segment passes belong to the deployed c+ only and are outside the certificate.

## Datasets

Public Hugging Face datasets, used under their original licenses: `xTRam1/safe-guard-prompt-injection` (training and threshold selection) and `deepset/prompt-injections` (cross-corpus transfer), plus the NotInject over-defense benchmark, a JailbreakBench behavior set for jailbreak transfer, and curated human-verified Arabic and Spanish injection sets (with romanized Arabic) for the cross-lingual study.

## License

MIT. See [`LICENSE`](LICENSE).

## Authors

Shaikhah Alkhadhr (corresponding, s.alkhadhr@ku.edu.kw), Heba Alturki, and Aseel Alqemlas. Information Science Department, Kuwait University. See [`CITATION.cff`](CITATION.cff).
