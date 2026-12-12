# Adaptive evaluation at a glance (Figure 3 of the revised paper)

Produced by `python code/npl_family_grid.py` (seconds, no model needed). It reads only
existing results and runs no attack:

- `results/budget/budget_sweep.csv`: defense-aware random search, c+, 8x budget
- `results/strong_attack/strong_attack.csv`: score-guided attacker, c+, at most 128 queries per input
- `results/uncertified/uncertified_attack.csv`: attacks outside the search, 8x, no blocking

Each cell is the worst recall under attack found for a family (minimum over its operators),
on the 300 attacked test positives. `family_grid.tex` is the shaded LaTeX table used in the
paper (needs `colortbl` and a colour named `gridblue`). Shading is the share of clean recall kept.
For encodings the attacker also picks a carrier sentence, so B3's value can exceed its clean
recall (exact worst case over carriers: 0.40, see `results/budget/encoding_exact_worst.csv`).
