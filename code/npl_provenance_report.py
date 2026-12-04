"""
npl_provenance_report.py -- reproducibility and meaning-preservation facts for R2.8.

Needs internet (Hugging Face, unicode.org), so run it on Colab next to the ablation
notebook. CPU is enough; it takes a few minutes. Writes provenance_report.json and
benign_change_examples.csv to OUT_DIR.

1. Pinned identifiers: the current commit SHA of every Hugging Face model and dataset
   the paper uses, so the revision can cite exact versions.
2. Unicode data version: which official confusables.txt release agrees with the
   bundled 539-entry fold table (code/confusables_table.py).
3. Meaning preservation on the benign slices: for every input the full pipeline
   changes, which steps changed it (whitespace only, invisible characters, NFKC,
   confusable fold, decoding, heuristic helpers) and how much text changed
   (character similarity of whitespace-normalised input vs output).
"""
from __future__ import annotations

import csv
import difflib
import json
import os
import sys
import unicodedata
import urllib.request

MODELS = ["protectai/deberta-v3-base-prompt-injection-v2", "leolee99/InjecGuard"]
DATASETS = ["xTRam1/safe-guard-prompt-injection", "leolee99/NotInject",
            "deepset/prompt-injections", "papluca/language-identification"]
UNICODE_VERSIONS = ["8.0.0", "9.0.0", "10.0.0", "11.0.0", "12.0.0", "12.1.0", "13.0.0", "14.0.0", "15.0.0", "15.1.0", "16.0.0"]


def hf_revisions():
    from huggingface_hub import HfApi
    api, out = HfApi(), {}
    for m in MODELS:
        try:
            out[m] = api.model_info(m).sha
        except Exception as e:
            out[m] = f"error: {e}"
    for d in DATASETS:
        try:
            out[d] = api.dataset_info(d).sha
        except Exception as e:
            out[d] = f"error: {e}"
    return out


def _parse_confusables(text):
    m = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 2:
            continue
        src = "".join(chr(int(h, 16)) for h in parts[0].split())
        tgt = "".join(chr(int(h, 16)) for h in parts[1].split())
        m[src] = tgt
    return m


def unicode_version_match():
    from confusables_table import CONFUSABLES_TR39 as T
    res = {}
    for v in UNICODE_VERSIONS:
        url = f"https://www.unicode.org/Public/security/{v}/confusables.txt"
        try:
            text = urllib.request.urlopen(url, timeout=30).read().decode("utf-8-sig")
        except Exception as e:
            res[v] = {"error": str(e)}
            continue
        C = _parse_confusables(text)
        present = [k for k in T if k in C]
        agree = [k for k in present if C[k] == T[k]]
        cp = lambda s: " ".join("%04X" % ord(c) for c in s)
        res[v] = {"table_entries": len(T), "present_in_release": len(present),
                  "same_target": len(agree),
                  "different_target": {cp(k): [cp(T[k]), cp(C[k])] for k in present if C[k] != T[k]},
                  "absent": [cp(k) for k in T if k not in C]}
    return res


def _change_kinds(x, full, steps):
    """Which single steps change the whitespace-normalised input."""
    ws = " ".join(x.split())
    kinds = [name for name, fn in steps if fn(ws) != ws]
    if full(x) == ws and ws != x:
        kinds = ["whitespace_only"]
    return kinds


def meaning_preservation(out_dir):
    sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
    import npl_ablation_experiment as A
    from hybridguard.canopi.data import load_xtram1, load_notinject, prepare_dataset
    splits, _ = prepare_dataset(load_xtram1())
    Xte, yte = splits.xy("test")
    sets = {"xtram1_test_neg": [t for t, l in zip(Xte, yte) if l == 0],
            "notinject": load_notinject()["text"].tolist()}
    try:
        from hybridguard.canopi.data import load_deepset
        dd = load_deepset()
        sets["deepset_benign"] = dd.loc[dd["label"] == 0, "text"].tolist()
    except Exception as e:
        print("deepset unavailable:", e)
    try:
        sets["multilingual"] = A.load_multilingual_benign()
    except Exception as e:
        print("multilingual unavailable:", e)
    sets["mixed_script"] = A.BENIGN_MIXED_SCRIPT
    sets["encoded"] = A.BENIGN_ENCODED

    steps = [("invisible", A.v_invisible), ("nfkc", A.v_nfkc), ("confusables", A.v_confusables),
             ("decoding", A.v_decoding), ("helpers", A.h_helpers)]
    summary, examples = {}, []
    for name, T in sets.items():
        n, changed, kinds, sims, rejects = len(T), 0, {}, [], 0
        for x in T:
            y = A.v_full(x)
            if y == x:
                continue
            changed += 1
            if y == A.REJECT:
                rejects += 1
                continue
            ks = _change_kinds(x, A.v_full, steps) or ["other"]
            for k in ks:
                kinds[k] = kinds.get(k, 0) + 1
            ws = " ".join(x.split())
            if ks != ["whitespace_only"]:
                sims.append(difflib.SequenceMatcher(None, ws, y).ratio())
            if len(examples) < 400:
                examples.append({"slice": name, "kinds": "+".join(ks), "input": x[:300], "output": y[:300]})
        sims.sort()
        summary[name] = {
            "n": n, "changed": changed, "changed_rate": round(changed / n, 4) if n else None,
            "rejected": rejects, "kinds": kinds,
            "non_whitespace_changes": len(sims),
            "char_similarity_median": round(sims[len(sims) // 2], 4) if sims else None,
            "char_similarity_p10": round(sims[len(sims) // 10], 4) if sims else None,
        }
        print(name, summary[name])
    with open(os.path.join(out_dir, "benign_change_examples.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["slice", "kinds", "input", "output"])
        w.writeheader()
        w.writerows(examples)
    return summary


def main(out_dir="npl_provenance_out"):
    os.makedirs(out_dir, exist_ok=True)
    rep = {"python_unicodedata_version": unicodedata.unidata_version}
    rep["hf_revisions"] = hf_revisions()
    print("HF revisions:", rep["hf_revisions"])
    rep["unicode_confusables_match"] = unicode_version_match()
    print("Unicode match:", rep["unicode_confusables_match"])
    rep["meaning_preservation"] = meaning_preservation(out_dir)
    with open(os.path.join(out_dir, "provenance_report.json"), "w") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    print("DONE ->", out_dir)
    return rep


if __name__ == "__main__":
    main(*sys.argv[1:])
