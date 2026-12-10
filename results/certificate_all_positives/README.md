# Certificate checks on all test positives

Produced by `PYTHONPATH=src:code python code/npl_certificate_all_positives.py` (CPU, about 3 min, downloads the public xTRam1, NotInject, deepset and papluca datasets).
`report.json` has one block for the current decoder (one scheme per `decode_one_layer` call) and one for the former decoder (all schemes in one call).

| Check | Current decoder | Former decoder |
|---|---|---|
| Idempotence, xTRam1 test positives | 604 / 604 | 604 / 604 |
| Idempotence, benign inputs of Table 5 | 2,749 / 2,749 | 2,749 / 2,749 |
| Closure soundness, `sample_closure` (16 per positive) | 9,664 / 9,664 | 9,619 / 9,664 |
| Extended (a4), every hypothesis met | 6,860 / 6,860 | 6,845 / 6,860 |
| Extended (a4), violates the (a1) gate condition | 2,694 / 2,695 | 2,694 / 2,695 |
| Extended (a4), violates (s) | 0 / 1 | 0 / 1 |
| Extended (a4), a layer below the minimum length (outside the theorem) | 16 / 108 | 16 / 108 |

All 604 positives meet the clean-text hypotheses (normal form is not the reject symbol, no fold-table character).
Every failure of the former decoder is a hex-looking run inside a base64 layer of full-width text that the hex step decoded in the same call.
