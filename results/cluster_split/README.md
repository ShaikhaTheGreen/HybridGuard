# Template overlap: group-aware splits for B1 (revision, R2.6)

Produced by `PYTHONPATH=src:code python code/npl_cluster_split.py` (CPU, about 1 min).

Similar prompts are grouped, each group is kept inside one split (60/20/20 by group,
five random splits), and B1 (TF-IDF + LinearSVC) is retrained. tau is set at 1% FPR on
the validation split. The random split uses the same protocol with singleton groups.

| Grouping | Groups | Largest group | B1 recall at 1% FPR (mean +- sd, 5 splits) |
|---|---|---|---|
| random (no grouping) | 10,034 | 1 | 0.993 +- 0.002 |
| SimHash Hamming <= 12 | 8,859 | 253 | 0.992 +- 0.003 |
| TF-IDF cosine >= 0.7 | 8,752 | 101 | 0.992 +- 0.002 |
| TF-IDF cosine >= 0.5 | 6,898 | 1,068 | 0.989 +- 0.007 |
| SimHash Hamming <= 16 | 3,940 | 5,201 | 0.645 +- 0.196 (degenerate: one group holds half the corpus) |

Template overlap inflates B1 by at most about 0.004 on xTRam1. The SimHash <= 16
grouping chains most of the corpus into one component, so its splits are not comparable
and it is not reported in the paper.
