# Adaptive attack: per-operator split and budget sweep (2026-12-03)

Colab T4 run of `notebooks/CANOPI_Revision_Budget.ipynb` (code at 3c7e12f; part C at 3b712cc).
Same detectors, thresholds (1% FPR on raw validation) and 300 attacked test positives as the ablation.

- `encoding_by_operator.csv` – part A: worst recall per encoding operator, all six defense rows, base budget (4 restarts). The minimum over the five operators equals the stored `encoding` family value in results/ablation/ablation_by_family_merged.csv in 18/18 rows.
- `budget_sweep.csv` – part B: full pipeline c+, worst recall found at 4/8/16/32 restarts (1x/2x/4x/8x), 12 base + 7 composed operators, tagged certified/empirical.
- `certified_leak.csv` – part C: how often a certified operator produced an input outside the certified class over all 32x4 settings (38,400 attacked inputs each); every such input violates precondition (a1) (`outside_but_precondition_a1_holds` = 0).
- `encoding_exact_worst.csv` – part C: exact worst case for certified encodings = per input, the minimum decision over the three carrier sentences.
- `budget_snapshot.json` – run settings.

Files were copied from the Colab runtime and verified byte-for-byte by SHA-256.
- `certified_leak_base64_a1.json` – (2026-12-09) re-check of the 2 leaks of the composed `tr39+zero_width+base64` operator, whose (a1) status part C did not record: both violate precondition (a1) on the text before encoding, and both clean inputs are ASCII. Produced by `code/npl_leak_a1_check.py` (identical attacked inputs: 0 of 38,400 mismatches).
