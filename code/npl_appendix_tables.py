"""Recompute Appendix Tables A.6 and A.7 from the released per-seed files.

A.6: results/in_domain/numbers_snapshot_diamond.json (per-seed R@1%FPR, xTRam1 test).
A.7: results/crosslingual/crosslingual_per_seed.csv (per-seed recall, cross-lingual sets).
Means over the five pre-registered seeds {42, 2025, 7, 1337, 314}; A.7 intervals are
t-based (n=5, df=4) and clipped to [0, 1]. Writes results/crosslingual/table_a7.csv.

Run from the repository root:  python code/npl_appendix_tables.py
"""
import csv, json, math, statistics as st

T975_DF4 = 2.7764451051977987


def table_a6():
    snap = json.load(open("results/in_domain/numbers_snapshot_diamond.json"))
    vals = {}
    for seed_rows in snap["per_seed"]:
        for r in seed_rows:
            vals.setdefault(r["detector"], []).append(r["R_at_1pctFPR"])
    print("Table A.6  R@1%FPR mean +- s.d. over seeds")
    for k, v in vals.items():
        print(f"  {k:20s} {st.mean(v):.3f} +- {st.stdev(v):.3f}")


def table_a7():
    rows = list(csv.DictReader(open("results/crosslingual/crosslingual_per_seed.csv")))
    vals = {}
    for r in rows:
        vals.setdefault((r["model"], r["lang"]), []).append(float(r["recall"]))
    out = []
    for (model, lang), v in sorted(vals.items()):
        m = st.mean(v)
        h = T975_DF4 * st.stdev(v) / math.sqrt(len(v))
        out.append({"model": model, "lang": lang, "n_seeds": len(v), "mean": round(m, 4),
                    "ci_lo": round(max(0.0, m - h), 4), "ci_hi": round(min(1.0, m + h), 4)})
    with open("results/crosslingual/table_a7.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print("Table A.7  mean [95% CI]")
    for o in out:
        print(f"  {o['model']:26s} {o['lang']:9s} {o['mean']:.2f} [{o['ci_lo']:.2f}, {o['ci_hi']:.2f}]")


if __name__ == "__main__":
    table_a6()
    table_a7()
