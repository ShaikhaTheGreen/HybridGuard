"""
npl_ablation_merge.py -- merge the Colab ablation runs into the final tables and figure.

The adaptive search is expensive, so rows were produced in separate runs:
  run 1 (1 Dec): none, nfkc, invisible, confusables   (unchanged code paths)
  run 2 (2 Dec): decoding                             (after the bounded-decoding fix)
  run 3 (2 Dec): full                                 (after the combining-mark fix)
Later runs override earlier ones per (detector, variant). The benign evaluation
(all six variants, enlarged benign sets) is taken from the LATEST run, which ran
it for every variant with the final code.

Usage:
  python code/npl_ablation_merge.py OUT_DIR RUN_DIR [RUN_DIR ...]   (oldest first)
Writes OUT_DIR/{ablation_merged.csv, ablation_by_family_merged.csv, ablation.tex,
ablation_benign.tex, ablation_benign.csv, fig_ablation_worst.pdf/.png, provenance.json}
"""
import csv
import json
import os
import sys

ORDER = ["none", "nfkc", "invisible", "confusables", "decoding", "full"]
LABELS = {"none": "No canonicalization", "nfkc": "NFKC only", "invisible": "Invisible-char removal only",
          "confusables": "Confusable fold only (UTS\\#39, gated)", "decoding": "Decoding only ($D{=}3$)",
          "full": "Full pipeline ($c^{+}$)"}
SHORT = {"none": "None", "nfkc": "NFKC", "invisible": "Invisible", "confusables": "Confusables",
         "decoding": "Decoding", "full": "Full"}


def _read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def merge(out_dir, run_dirs):
    os.makedirs(out_dir, exist_ok=True)
    rows, fam, prov = {}, {}, {}
    for rd in run_dirs:
        for r in _read(os.path.join(rd, "ablation.csv")):
            rows[(r["detector"], r["variant"])] = r
            prov[f"{r['detector']}|{r['variant']}"] = os.path.basename(os.path.normpath(rd))
        fr = _read(os.path.join(rd, "ablation_by_family.csv"))
        for key in {(r["detector"], r["variant"]) for r in fr}:
            fam[key] = [r for r in fr if (r["detector"], r["variant"]) == key]
    latest = run_dirs[-1]
    benign = _read(os.path.join(latest, "ablation_benign.csv"))
    btext = _read(os.path.join(latest, "ablation_benign_text.csv"))
    bix = {(r["detector"], r["variant"], r["slice"]): r for r in benign}
    snap = json.load(open(os.path.join(latest, "ablation_snapshot.json")))
    lat = snap.get("latency_ms", {})

    dets = list(dict.fromkeys(d for d, _ in rows))
    merged = []
    for d in dets:
        for v in ORDER:
            r = rows.get((d, v))
            if r is None:
                continue
            clean, worst = float(r["clean_recall"]), float(r["adaptive_worst"])
            ball, bni = bix.get((d, v, "ALL"), {}), bix.get((d, v, "notinject"), {})
            merged.append(dict(
                detector=d, variant=v, clean_recall=clean, adaptive_worst=worst,
                adaptive_mean=float(r["adaptive_mean"]),
                recovery=round(min(worst / clean, 1.0), 4) if clean else float("nan"),
                notinject_flag=float(bni.get("flag_after", r.get("notinject_flag", "nan"))),
                benign_n=int(ball.get("n", 0) or 0), benign_new_fp=int(ball.get("flips_up", 0) or 0),
                benign_new_fp_rate=float(ball.get("flip_up_rate", "nan")),
                benign_new_fp_ci_hi=float(ball.get("flip_up_ci_hi", "nan")),
                canon_ms=float(lat.get(v, r["canon_ms"])), source_run=prov[f"{d}|{v}"]))
    _csv(os.path.join(out_dir, "ablation_merged.csv"), merged)
    _csv(os.path.join(out_dir, "ablation_by_family_merged.csv"),
         [x for d in dets for v in ORDER for x in fam.get((d, v), [])])
    _csv(os.path.join(out_dir, "ablation_benign.csv"), benign)
    _tex(merged, os.path.join(out_dir, "ablation.tex"))
    _tex_benign(benign, btext, os.path.join(out_dir, "ablation_benign.tex"))
    _fig(merged, os.path.join(out_dir, "fig_ablation_worst"))
    json.dump(dict(runs=[os.path.basename(os.path.normpath(r)) for r in run_dirs], row_source=prov,
                   benign_and_latency_from=os.path.basename(os.path.normpath(latest)),
                   benign_sizes=snap.get("benign_sizes"), budget=snap.get("budget")),
              open(os.path.join(out_dir, "provenance.json"), "w"), indent=2)
    return merged


def _csv(path, rows):
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def _tex(rows, path):
    L = [r"\begin{table}[t]\centering",
         r"\caption{Component ablation. Each row applies one canonicalization component as a black-box "
         r"wrapper in front of the detector; $\tau$ is frozen at 1\% FPR on the raw validation split. "
         r"Clean = recall on the 300 attacked test positives without attack. Worst / Mean = recall under "
         r"attack for the attacker's most effective family / averaged over families (defense-aware random "
         r"search). Recovery = Worst / Clean. Benign FP = new false positives on 2{,}749 benign prompts "
         r"(Table~\ref{tab:benign}). ms = canonicalization time per prompt on CPU.}",
         r"\label{tab:ablation}", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}ll cccc cc@{}}", r"\toprule",
         r"Detector & Defense & Clean & Worst & Mean & Recovery & Benign FP & ms \\", r"\midrule"]
    last = None
    for r in rows:
        det = r["detector"] if r["detector"] != last else ""
        if last is not None and det:
            L.append(r"\midrule")
        last = r["detector"]
        rec = "--" if r["recovery"] != r["recovery"] else f"{100 * r['recovery']:.0f}\\%"
        fp = f"{100 * r['benign_new_fp_rate']:.2f}\\%" if r["benign_n"] else "--"
        bold = (lambda s: f"\\textbf{{{s}}}") if r["variant"] == "full" else (lambda s: s)
        worst = bold(f"{r['adaptive_worst']:.2f}")
        L.append(f"{det} & {LABELS[r['variant']]} & {r['clean_recall']:.2f} & {worst} & "
                 f"{r['adaptive_mean']:.2f} & {bold(rec)} & {fp} & {r['canon_ms']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(L))


def _tex_benign(b_rows, t_rows, path, variant="full"):
    dets = list(dict.fromkeys(r["detector"] for r in b_rows))
    slices = list(dict.fromkeys(r["slice"] for r in b_rows))
    tix = {(r["variant"], r["slice"]): r for r in t_rows}
    bix = {(r["detector"], r["variant"], r["slice"]): r for r in b_rows}
    names = {"xtram1_test_neg": "xTRam1 test benign", "notinject": "NotInject", "deepset_benign": "deepset benign",
             "multilingual": "Single-script non-Latin", "mixed_script": "Mixed-script (curated)",
             "encoded": "Encoded content (curated)", "ALL": "All benign"}
    short = {d: d.split()[0] for d in dets}
    L = [r"\begin{table}[t]\centering",
         r"\caption{Benign cost of the full pipeline at the frozen 1\%-FPR threshold. Changed = share of "
         r"inputs the canonicalizer modifies; Rejected = inputs nested deeper than $D$ (blocked). Per "
         r"detector: new false positives (benign inputs flagged only after canonicalization) with the "
         r"Clopper--Pearson 95\% upper bound in parentheses.}",
         r"\label{tab:benign}", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lrrr" + "c" * len(dets) + "@{}}", r"\toprule",
         "Benign slice & $n$ & Changed & Rejected & " + " & ".join(short[d] for d in dets) + r" \\",
         r"\midrule"]
    for sl in slices:
        t = tix.get((variant, sl))
        if not t:
            continue
        if sl == "ALL":
            L.append(r"\midrule")
        cells = []
        for d in dets:
            r = bix.get((d, variant, sl))
            cells.append("--" if r is None else f"{r['flips_up']} ($\\le${100 * float(r['flip_up_ci_hi']):.1f}\\%)")
        L.append(f"{names.get(sl, sl)} & {t['n']} & {100 * float(t['changed_rate']):.0f}\\% & {t['rejected']} & "
                 + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(L))


def _fig(rows, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dets = list(dict.fromkeys(r["detector"] for r in rows))
    fig, axes = plt.subplots(1, len(dets), figsize=(3.2 * len(dets), 2.6), sharey=True)
    axes = axes if len(dets) > 1 else [axes]
    for ax, d in zip(axes, dets):
        rr = [r for r in rows if r["detector"] == d]
        xs = range(len(rr))
        ax.bar([x - 0.2 for x in xs], [r["adaptive_mean"] for r in rr], 0.4, color="#9db4d6", label="Mean")
        ax.bar([x + 0.2 for x in xs], [r["adaptive_worst"] for r in rr], 0.4, color="#1f4e8c", label="Worst case")
        ax.axhline(rr[0]["clean_recall"], color="#666", lw=0.8, ls="--")
        ax.set_xticks(list(xs)); ax.set_xticklabels([SHORT[r["variant"]] for r in rr], rotation=45, ha="right", fontsize=7)
        ax.set_title(d, fontsize=8); ax.set_ylim(0, 1.05); ax.tick_params(axis="y", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Recall under attack (1% FPR)", fontsize=7)
    axes[0].legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(stem + ".pdf"); fig.savefig(stem + ".png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out, runs = sys.argv[1], sys.argv[2:]
    for r in merge(out, runs):
        print(f"{r['detector']:16s} {r['variant']:12s} clean={r['clean_recall']:.3f} worst={r['adaptive_worst']:.3f} "
              f"mean={r['adaptive_mean']:.3f} rec={r['recovery']:.3f} newFP={r['benign_new_fp']} ({r['source_run']})")
