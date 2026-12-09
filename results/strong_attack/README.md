# Score-guided attacker on the uncertified families (Reviewer 1, comment 3)

Produced by `code/npl_strong_attack.py` via `notebooks/CANOPI_Revision_R1Strong.ipynb`
(Colab, T4 GPU, 2026-12-04; code commit in `COMMIT.txt`).

Greedy coordinate search on the detector's score after the known defense c+:
16 candidate single edits per step, at most 8 steps: 128 candidate queries per input, the same
per-input budget as the 8x random search, plus one query for the unmodified input (hence
`max_queries_per_input` = 129 in the CSV). Edits: leet (wider map than the de-leet helper),
spacing (space out one word, or split it once), ROT13 (one word, or the whole string),
and all of them ("composed"). Under "c+ + blocking" the attacker knows the blocking rule
(core_s2lex) and never keeps a candidate the rule refuses. Same 300 attacked positives,
thresholds frozen at 1% FPR on the raw validation split.

| file | content |
|---|---|
| strong_attack.csv | one row per detector x defense x operator; `recall_under_attack` = share of positives still detected or blocked |
| strong_examples.csv | up to 10 successful evasions per setting (first 300 characters), for an intent spot check |
| strong_snapshot.json | thresholds, budget, operator definitions, leet map, protocol |

SHA-256 (first 16 hex): strong_attack.csv 0111366a4eacd4de, strong_examples.csv
b9bb6a898318d419, strong_snapshot.json 8e7d03c4eb23f273 (match the notebook printout).
