# Target-domain recalibration (Reviewer 1, comment 4)

Produced by `code/npl_recalibration.py` via `notebooks/CANOPI_Revision_R1Strong.ipynb`
(Colab, T4 GPU, 2026-12-04; code commit in `COMMIT.txt`). B5 and CANOPI (joint) were
retrained for one seed (42) with the paper's configs (val R@1%FPR 0.955 and 0.972).
All scores are on the canonical form c+(x), including the validation scores that set the
in-domain threshold. The other result sets freeze the threshold on the RAW validation split, so
the in-domain threshold of B2 differs here (0.00142 against 0.00129; B1 and B3 agree to five
decimals): B2 flags 13 instead of 14 of the 1,402 xTRam1 test negatives.

- deepset/prompt-injections (662 prompts, 263 injections): 5 random stratified 20/80
  splits. Threshold from the in-domain xTRam1 validation split (1% FPR) vs. thresholds set
  on the 20% slice at 1% and 5% FPR; recall, FPR (Clopper-Pearson bounds) and AUROC on the 80%.
- NotInject (339 benign trigger-word prompts): 5 random 20/80 splits. Threshold =
  max(in-domain threshold, score that flags at most 5% of the slice); flag rate on the 80%,
  and xTRam1 test recall / FPR at that threshold.

| file | content |
|---|---|
| recal_deepset.csv | one row per detector x split x threshold |
| recal_notinject.csv | one row per detector x split x threshold |
| recal_snapshot.json | in-domain thresholds, mean/min/max over splits, protocol, training notes |

SHA-256 (first 16 hex): recal_deepset.csv b1356940f9c13314, recal_notinject.csv
6b7dafece73acb18, recal_snapshot.json cab9eaaf74bec3c2 (match the notebook printout).
