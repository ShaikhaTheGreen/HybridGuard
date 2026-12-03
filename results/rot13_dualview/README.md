# ROT13 dual-view benign cost (code/npl_rot13_dualview.py, commit 6d6f055)

Run on Colab (GPU), 2026-12-03, same frozen 1%-FPR thresholds as the ablation.
- `rot13_benign_counts.csv` (SHA-256 21ec7a8e4fcbd1b0ec35b5fb484505699ef6f46ddaeb4d423fc89a2aa9ba2585):
  the run's `rot13_benign.csv` without its `examples` text column (original file
  SHA-256 ab1c16afea519e923a966e7bdf52a685a6889591ec59786e28b5dc2d71b188a7).
- Rules: base = c+ decision; dual = base OR f(rot13(c+(x))) >= tau; block / block_dual add the blocking rule.
- Paper numbers (ALL_2749, new false positives of `dual`): B1 93, B2 1,183, B3 522.
- The attack phase was stopped before completion (the benign cost already rules the dual view out),
  so no attack-side numbers are reported.
