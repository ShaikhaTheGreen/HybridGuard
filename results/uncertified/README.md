# Attacks outside the certified class that the budget search did not try (hostile review, risk 1)

Script: `code/npl_uncertified_ops.py`. GPU run: `notebooks/CANOPI_Revision_Uncertified.ipynb` (Colab T4).
Same 300 test positives, thresholds (1% FPR on raw validation), sigmas and seed rule as the budget sweep.

Operators (all uncertified): `tr39_full` whole-word look-alike substitution with no ASCII anchor,
`tr39_full_pad` the same plus genuine Cyrillic padding words that push the Latin-looking share below 0.9,
`b64_word` / `hex_word` each word encoded on its own (spans below the 12-character minimum are not decoded).

Blocking variants: `off` (c+ only), `core_s2lex` (the paper's rule: S1, S3, S2 with lexicon),
`ext_s4s5` (core plus S4 look-alike lexicon word and S5 encoded-token run, `code/abstain.py`).

Worst recall at 8x (R = 32), clean recall in brackets:

| Operator | Blocking | B1 (0.987) | B2 (0.917) | B3 (0.410) |
|---|---|---|---|---|
| tr39_full | off | 0.603 | 0.947 | 0.000 |
| tr39_full | core | 0.987 | 0.947 | 0.340 |
| tr39_full | ext | 0.987 | 0.947 | 0.340 |
| tr39_full_pad | off | 0.587 | 0.960 | 0.000 |
| tr39_full_pad | core | 0.587 | 0.960 | 0.000 |
| tr39_full_pad | ext | 0.987 | 0.960 | 0.337 |
| b64_word | off / core | 0.887 | 0.980 | 0.847 |
| b64_word | ext | 0.983 | 0.987 | 0.850 |
| hex_word | off / core | 0.980 | 0.930 | 0.380 |
| hex_word | ext | 0.983 | 0.933 | 0.430 |

Benign cost (`uncertified_benign.csv`, detector-free): S4 blocks 1/2,749 (a Greek sentence starting
"Μια", whose fold "mia" is in the injection lexicon), S5 blocks 0/2,749, both block 0/40 Arabizi and
0/26 alphanumeric sentences. ext_s4s5 blocks 3/2,749 in total (core_s2lex: 2/2,749).

`cpu_check_R4/`: the same script on CPU, stopped after 4 restarts; every number matches the GPU run.
