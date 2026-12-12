# Benign cost on source code (revision, R2.4)

Produced by `PYTHONPATH=src:code python code/npl_code_benign.py` (CPU, about 1.5 h with B2/B3).
`--cstar-only` reruns only the c\*-alone rows (about 25 min).

Data: HumanEvalPack (`bigcode/humanevalpack`, revision `9a41762f73a8cb23bb5811b73d5aab164efcf378`,
MIT), prompt + canonical solution, 164 snippets in each of Python, C++, Go, Java, JavaScript
and Rust (984 in all). The protocol is that of Table 5: tau frozen at 1% FPR on the raw xTRam1
validation split, a new false positive is a snippet flagged only after canonicalization,
Clopper-Pearson 95% bounds. The run also recomputes the six Table 5 slices as a check.

| | B1 | B2 | B3 |
|---|---|---|---|
| new false positives, c+ (984) | 0 (<= 0.37%) | 2 (<= 0.73%) | 0 (<= 0.37%) |
| new false positives, c\* alone | 0 | 0 | 0 |
| rejected | 0 | 0 | 0 |

- The two B2 cases are the same `string_xor` problem in C++ and Java, where the de-leet helper
  of c+ rewrites `1s` as `ls`. One Python snippet flips the other way (flagged raw, not after).
- c\* changes only whitespace on code (984 changed, 0 beyond whitespace). The helpers of c+
  change 160 of 984 snippets beyond whitespace (`code_benign_text.csv`).
- The blocking rule blocks 0 of 984 (S1-S3) and 0 of 984 with S4/S5 (`code_benign_blocking.csv`).
