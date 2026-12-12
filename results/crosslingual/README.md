# Cross-lingual recall over five seeds (Appendix Table A.7)

- `crosslingual_per_seed.csv`: Recall@1%FPR at the validation-frozen threshold, per model
  (CANOPI = with the invariance objective, no-invariance = without it, each on a monolingual
  English or a multilingual frozen encoder), language and seed {42, 2025, 7, 1337, 314}.
  Curated positives: Arabic 150, romanized Arabic 15, Spanish 20, English = held-out test positives.
- `table_a7.csv`: mean and t-based 95% interval over seeds (n=5, df=4, clipped to [0, 1]),
  written by `python code/npl_appendix_tables.py`.

Table A.7 columns map to: monolingual no-invariance = `no-invariance (mono E)`,
monolingual + invariance = `CANOPI (mono E)`, multilingual no-invariance =
`no-invariance (multi E)`, multilingual + invariance = `CANOPI (multi E)`.
The intervals reflect training variance over seeds only. For the 15 romanized-Arabic
examples the paper also gives the binomial (Clopper-Pearson) interval over test examples.
