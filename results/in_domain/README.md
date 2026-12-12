# In-domain detection on xTRam1 (Appendix Table A.6)

Source of Appendix Table A.6 (`tab:main`), Recall at 1% FPR on the xTRam1 test split
at the validation-frozen threshold.

- `numbers_snapshot_diamond.json`: per-seed values for the five pre-registered seeds
  {42, 2025, 7, 1337, 314} (`per_seed`) and McNemar tests (`mcnemar`).
- `main_results_agg.csv`: mean, standard deviation and 95% interval over the seeds, plus
  AUROC and AUPRC. External baselines (TF-IDF+SVM, DeBERTa-v3, InjecGuard) are
  deterministic, so their standard deviation is 0.

| Table A.6 row | file row | R@1%FPR (mean ± s.d.) |
|---|---|---|
| B1 TF-IDF+LinearSVM | tfidf_svm | 0.9884 |
| B6 invariance-only | B6_invariance | 0.9623 ± 0.0039 |
| CANOPI (joint) | CANOPI | 0.9586 ± 0.0047 |
| B7 partial-AUC-only | B7_pauc | 0.9580 ± 0.0066 |
| B5 embedding | B5_embedding | 0.9543 ± 0.0053 |
| B2 DeBERTa-v3 | protectai/deberta | 0.9238 |
| B3 InjecGuard | InjecGuard | 0.4272 |

These five-seed runs predate the revision. The revision's operating-point file
(results/operating_point/operating_point.json) reports test recall at the frozen threshold
for B1 to B3 from its own run, and the adaptive and ablation tables use their own
clean-recall column on the 300 evaluated positives.
