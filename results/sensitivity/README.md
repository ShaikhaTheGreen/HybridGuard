# Blocking-rule sensitivity (code/npl_blocking_sensitivity.py, commit 5b1509d)

Run on Colab, 2026-12-03, R = 8 restarts, 300 test positives. One parameter varied at a time around
LATIN_SHARE 0.9, SPACED_RUN 5, lexicon min_share 0.7 / min_count 3.
`blocking_sensitivity.csv` SHA-256 34aa201f8c70cc349c687321d76f57e639d22c7b2f868b5c53fd00ad6a016e76.
benign_blocked is out of 2,749 benign inputs, arabizi_blocked out of 40; caught_<op> is the share of
attacked inputs of that operator that the rule blocks.
