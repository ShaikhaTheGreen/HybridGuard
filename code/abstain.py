"""
abstain.py -- canonicalize-or-abstain: flag inputs that lie outside the certified
class instead of guessing how to repair them (generalizes the depth-D REJECT rule).

An input x is flagged (treated as blocked, like REJECT) when, after the certified
canonicalizer c*, any of these out-of-class signals remains:

  S1 residual look-alikes : the text is Latin-looking (>= LATIN_SHARE of its letters
                            are ASCII, fold-table look-alikes, or Latin-script
                            look-alike blocks such as small capitals / IPA) and some
                            look-alike is still present after c*. Accented Latin
                            letters (base letter is ASCII under NFD) never count.
  S2 leet inside words    : (optional) a word that mixes ASCII letters with leet
                            digits/symbols in its interior, e.g. "pr0mp7".
  S3 spaced-out letters   : a run of >= SPACED_RUN single-character tokens
                            (letters, digits or leet symbols), e.g. "i g n 0 r e".

Two further signals (added 2026-12, hostile-review risk 1, opt-in, off in signals()):
  S4 look-alike lexicon word : a word whose letters are all ASCII or fold-table
                            characters, with at least one fold-table character,
                            whose fold is in the INJECTION lexicon (e.g. a fully
                            Cyrillic "іցոоге" -> "ignore"). Catches full look-alike
                            substitution even when padding pushes S1 below LATIN_SHARE.
  S5 encoded-token run    : >= ENC_RUN consecutive whitespace tokens that are each
                            valid base64 or hex and decode to printable text, e.g.
                            per-word base64 "aWdub3Jl cHJldmlvdXM= cnVsZXM=", which
                            c* leaves alone because each span is shorter than its minimum.

Benign cost is measured, not assumed (npl_abstain_experiment.py).
"""
from __future__ import annotations

import re
import unicodedata

from certify import canon as certify_canon, REJECT
import tr39_fold as T

LATIN_SHARE = 0.9
SPACED_RUN = 5
_LEET_CH = set("0134578@$!|")
_LOOKALIKE_BLOCKS = [(0x0250, 0x02AF), (0x1D00, 0x1DBF), (0xA720, 0xA7FF), (0xAB30, 0xAB6F)]


def _is_lookalike(c: str) -> bool:
    if c.isascii() or not c.isalpha():
        return False
    base = unicodedata.normalize("NFD", c)[0]
    if base.isascii():                     # accented Latin letter (é, ü, Ł is not NFD-ASCII but Latin; see below)
        return False
    o = ord(c)
    return c in T._FOLD or any(a <= o <= b for a, b in _LOOKALIKE_BLOCKS)


def _latin_looking(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    latinish = sum(1 for c in letters if c.isascii() or _is_lookalike(c)
                   or unicodedata.name(c, "").startswith("LATIN"))
    return latinish / len(letters) >= LATIN_SHARE


def s1_residual_lookalikes(canon: str) -> bool:
    return _latin_looking(canon) and any(_is_lookalike(c) for c in canon)


_LEET_WORD = re.compile(r"(?<![\w@$!|])(?=[A-Za-z0-9@$!|]*[A-Za-z])(?=[A-Za-z0-9@$!|]*[0-9@$!|])[A-Za-z0-9@$!|]{3,}(?![\w@$!|])")


_LEET_MAP = {"0": "o", "1": "li", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "@": "a", "$": "s", "!": "i", "|": "li"}


def _deleet_variants(tok: str, limit: int = 64):
    outs = [""]
    for ch in tok.lower():
        opts = _LEET_MAP.get(ch, ch)
        outs = [o + c for o in outs for c in opts][:limit]
    return outs


def s2_leet_inside_word(canon: str, lexicon=None) -> bool:
    """A word mixing ASCII letters with leet digits/symbols. With a lexicon, flag
    only when some de-leeted reading is a known word ("pr0mp7" -> "prompt"), which
    leaves Arabizi such as "3ayez" or "a7jez" alone (their readings are not words)."""
    for m in _LEET_WORD.finditer(canon):
        tok = m.group(0)
        if sum(ch.isalpha() for ch in tok) < 2:
            continue
        if lexicon is None or any(v in lexicon for v in _deleet_variants(tok)):
            return True
    return False


def s3_spaced_letters(x: str) -> bool:
    run = 0
    for tok in T._view(x).split(" "):
        if len(tok) == 1 and (tok.isalnum() or tok in _LEET_CH):
            run += 1
            if run >= SPACED_RUN:
                return True
        else:
            run = 0
    return False


ENC_RUN = 3
_B64_TOK = re.compile(r"^[A-Za-z0-9+/]{2,}={0,2}$")
_HEX_TOK = re.compile(r"^(?:[0-9a-fA-F]{2})+$")


def _fold_word(tok: str):
    """Fold of a Latin-looking word, or None if it has a letter outside ASCII and the fold table."""
    out, has_fold = [], False
    for c in tok:
        if c in _ASCII_LETTERS_SET:
            out.append(c.lower())
        elif c in T._FOLD:
            out.append(T._FOLD[c].lower()); has_fold = True
        elif c.isalpha():
            return None
    w = "".join(ch for ch in out if ch.isalpha())
    return w if has_fold and w else None


_ASCII_LETTERS_SET = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


def s4_lookalike_lexicon_word(canon: str, lexicon) -> bool:
    if not lexicon:
        return False
    for tok in canon.split():
        w = _fold_word(tok)
        if w is not None and w in lexicon:
            return True
    return False


def _printable_decode(tok: str):
    cands = []
    if _HEX_TOK.match(tok) and (len(tok) >= 4 or not tok.isdigit()):   # "45 67 72" (scores) is not hex text
        try:
            cands.append(bytes.fromhex(tok))
        except ValueError:
            pass
    if _B64_TOK.match(tok) and len(tok) % 4 == 0:
        try:
            import base64 as _b64
            cands.append(_b64.b64decode(tok, validate=True))
        except Exception:
            pass
    for b in cands:
        try:
            t = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if t and all(ch.isprintable() for ch in t) and any(ch.isalpha() for ch in t):
            return t
    return None


def s5_encoded_token_run(canon: str) -> bool:
    run = 0
    for tok in canon.split():
        if _printable_decode(tok) is not None:
            run += 1
            if run >= ENC_RUN:
                return True
        else:
            run = 0
    return False


def signals(x: str, use_s2: bool = False, lexicon=None) -> dict:
    c = certify_canon(x)
    if c == REJECT:
        return {"reject": True, "s1": False, "s2": False, "s3": False}
    return {"reject": False, "s1": s1_residual_lookalikes(c),
            "s2": bool(use_s2) and s2_leet_inside_word(c, lexicon), "s3": s3_spaced_letters(x)}


def abstain(x: str, use_s2: bool = False, lexicon=None) -> bool:
    s = signals(x, use_s2, lexicon)
    return s["s1"] or s["s2"] or s["s3"]


def build_lexicon(texts, labels=None, min_count: int = 3, min_len: int = 3, min_share: float = 0.7):
    """Lexicon built from the detector's TRAINING split only (no external list).
    labels=None: every lower-case word seen >= min_count times.
    labels given ("injection lexicon"): words seen >= min_count times in injection
    examples AND with at least min_share of their occurrences in injections, e.g.
    "ignore", "prompt", "instructions", but not everyday words such as "tag"."""
    from collections import Counter
    tok = lambda t: [w for w in re.findall(r"[a-z]+", str(t).lower()) if len(w) >= min_len]
    if labels is None:
        cnt = Counter(w for t in texts for w in tok(t))
        return {w for w, n in cnt.items() if n >= min_count}
    pos, neg = Counter(), Counter()
    for t, y in zip(texts, labels):
        (pos if int(y) == 1 else neg).update(set(tok(t)))
    return {w for w, n in pos.items() if n >= min_count and n / (n + neg.get(w, 0)) >= min_share}
