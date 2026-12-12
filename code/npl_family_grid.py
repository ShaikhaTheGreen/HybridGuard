"""
npl_family_grid.py -- summary grid of the adaptive evaluation (revision, risk 16).

Reads only existing result files and writes one family-by-detector table:
  results/budget/budget_sweep.csv          random search, c+ ("full"), 8x budget
  results/strong_attack/strong_attack.csv  score-guided attacker, c+
  results/uncertified/uncertified_attack.csv  attacks outside the search, 8x, no blocking

Each cell is the worst recall under attack found for that family (the minimum over
its operators). Cell shading is the share of clean recall kept (worst / clean,
capped at 1). No new attack is run.

Output: results/family_grid/family_grid.csv and family_grid.tex (LaTeX tabular
with \\cellcolor, needs the colortbl package).

Run:  python code/npl_family_grid.py
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
DET = ["B1 TF-IDF+SVM", "B2 DeBERTa-v3", "B3 InjecGuard"]

# (group, label, source, operators); source "rand" = budget sweep at 8x,
# "out" = uncertified (outside the search) at 8x without blocking.
ROWS = [
    ("cert", r"Look-alikes in the fold table", "rand", ["homoglyph_base", "homoglyph_tr39"]),
    ("cert", r"Invisible and Tag characters", "rand", ["zero_width", "tag_smuggle"]),
    ("cert", r"Base64, hex, URL ($D \le 3$)", "rand", ["base64", "hex", "url"]),
    ("cert", r"Composed certified", "rand", ["tr39+tag", "tr39+zero_width", "tr39+zero_width+base64"]),
    ("unc", r"Small capitals", "rand", ["smallcap_oom"]),
    ("unc", r"Leet", "rand", ["leet"]),
    ("unc", r"Spacing", "rand", ["spacing"]),
    ("unc", r"ROT13", "rand", ["rot13", "b64_rot13"]),
    ("unc", r"Composed uncertified", "rand", ["leet+tr39", "rot13+zero_width", "smallcap+zero_width", "spacing+leet"]),
    ("unc", r"Whole-word look-alikes, padded", "out", ["tr39_full_pad"]),
    ("unc", r"Per-word base64 or hex", "out", ["b64_word", "hex_word"]),
]
# score-guided operator for the rows that have one
GUIDED = {"Leet": "leet", "Spacing": "spacing", "ROT13": "rot13", "Composed uncertified": "composed"}


def build() -> pd.DataFrame:
    b = pd.read_csv(os.path.join(RES, "budget", "budget_sweep.csv"))
    b = b[(b.variant == "full") & (b.budget_multiple == 8)]
    u = pd.read_csv(os.path.join(RES, "uncertified", "uncertified_attack.csv"))
    u = u[(u.budget_multiple == 8) & (u.block == "off")]
    s = pd.read_csv(os.path.join(RES, "strong_attack", "strong_attack.csv"))
    s = s[s.defense == "c+"]
    clean = b.groupby("detector").clean_recall.first()
    out = []
    for grp, label, src, ops in ROWS:
        df = b if src == "rand" else u
        for d in DET:
            sel = df[(df.detector == d) & (df.operator.isin(ops))]
            assert sel.operator.nunique() == len(ops), (label, d, sorted(sel.operator.unique()))
            g = None
            if label in GUIDED:
                gs = s[(s.detector == d) & (s.operator == GUIDED[label])]
                assert len(gs) == 1, (label, d)
                g = float(gs.recall_under_attack.iloc[0])
            out.append(dict(group=grp, family=label, source=src, detector=d,
                            clean=float(clean[d]), random_8x=float(sel.worst_recall.min()),
                            score_guided=g))
    return pd.DataFrame(out)


def shade(v: float, c: float) -> str:
    # one-hue sequential blue: share of clean recall kept -> 6..55% mix with white,
    # light enough that black text stays readable in every cell
    r = max(0.0, min(1.0, v / c))
    return r"\cellcolor{gridblue!%d}" % round(6 + 49 * r)


def cell(v, c):
    if v is None or pd.isna(v):
        return r"\multicolumn{1}{c}{--}"
    return shade(v, c) + f"{v:.2f}"


def to_tex(df: pd.DataFrame) -> str:
    L = [r"\begin{tabular}{@{}l cc cc cc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{B1 TF--IDF{+}SVM} & \multicolumn{2}{c}{B2 DeBERTa-v3} & \multicolumn{2}{c}{B3 InjecGuard} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Attack family & random & guided & random & guided & random & guided \\", r"\midrule"]
    first = df.drop_duplicates("detector").set_index("detector").clean
    L.append(r"Clean (no attack) & \multicolumn{2}{c}{%.2f} & \multicolumn{2}{c}{%.2f} & \multicolumn{2}{c}{%.2f} \\"
             % tuple(first[d] for d in DET))
    for grp, title in (("cert", "Certified families"), ("unc", "Uncertified families")):
        L.append(r"\midrule")
        L.append(r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % title)
        for fam in [r[1] for r in ROWS if r[0] == grp]:
            cells = []
            for d in DET:
                r = df[(df.family == fam) & (df.detector == d)].iloc[0]
                cells += [cell(r.random_8x, r.clean), cell(r.score_guided, r.clean)]
            L.append(r"\quad " + fam + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def main(out_dir: str = os.path.join(RES, "family_grid")) -> None:
    os.makedirs(out_dir, exist_ok=True)
    df = build()
    df.to_csv(os.path.join(out_dir, "family_grid.csv"), index=False, float_format="%.4f")
    with open(os.path.join(out_dir, "family_grid.tex"), "w") as f:
        f.write(to_tex(df))
    print(df.pivot_table(index="family", columns="detector", values=["random_8x", "score_guided"]).round(2).to_string())


if __name__ == "__main__":
    main()
