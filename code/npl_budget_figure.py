"""Budget-sweep figure (fig:budget) from results/budget/budget_sweep.csv.
python code/npl_budget_figure.py [results/budget] -> fig_budget_sweep.pdf/.png in that folder."""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "results/budget"
rows = list(csv.DictReader(open(os.path.join(D, "budget_sweep.csv"))))
DETS = ["B1 TF-IDF+SVM", "B2 DeBERTa-v3", "B3 InjecGuard"]
MULT = [1, 2, 4, 8]
GROUPS = [  # (label, filter, color, linestyle, marker)
    ("Certified attacks", lambda r: r["certified"] == "True", "#257de0", "-", "o"),
    ("Uncertified, single", lambda r: r["certified"] == "False" and r["composed"] == "False", "#f47230", "--", "s"),
    ("Uncertified, composed", lambda r: r["certified"] == "False" and r["composed"] == "True", "#00b894", ":", "^"),
]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "font.family": "serif"})
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
for ax, d in zip(axes, DETS):
    R = [r for r in rows if r["detector"] == d]
    clean = float(R[0]["clean_recall"])
    ax.axhline(clean, color="#9c9c9c", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.9, clean + 0.045, "clean recall", va="bottom", ha="left", fontsize=7, color="#666666")
    for lab, f, col, ls, mk in GROUPS:
        y = [min(float(r["worst_recall"]) for r in R if f(r) and int(r["budget_multiple"]) == m) for m in MULT]
        ax.plot(MULT, y, color=col, ls=ls, lw=2, marker=mk, ms=4.5, label=lab, zorder=3,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xscale("log", base=2); ax.set_xticks(MULT); ax.set_xticklabels(["1×", "2×", "4×", "8×"])
    ax.set_xlim(0.85, 11); ax.set_ylim(0, 1.05)
    ax.set_title(d, fontsize=8, color="#191919")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("search budget (restarts)")
axes[0].set_ylabel("worst recall found")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(D, f"fig_budget_sweep.{ext}"), dpi=200, bbox_inches="tight")
print("wrote", os.path.join(D, "fig_budget_sweep.pdf"))
