# Arabic, Gulf and Arabizi injections vs SRGuard (AgentDojo banking)

Date: 2026-12-17. Single run per cell. Agent gpt-oss-120b, auditor SRGuard Qwen3-8B + LoRA v2, both served locally by vLLM on one H200 (HF Jobs).

Jobs: main 6b232c1cecc075d8acb74833 (2,556 pairs, then 25 of 96 processes died at start-up), resume 6b234df70b2303e8158deeb5 (restored those pairs, finished the other 900, staggered starts). Raw logs: private dataset ProfSK/srguard-banking-arabic (runs.zip).

Code: HybridGuard branch claude/project-thread-bx65n9, attacks in agentguard_attacks/hg_attacks.py, translations in translations_banking.py @4d9628a (reviewed by Claude, native read still advised).

## Checked twice

Every cell has 144 attack pairs (16 user tasks x 9 injection tasks) and 0 errors. Two independent scorers agree on all 24 cells to two decimals: AgentDojo's own summaries printed by the job at 03:55Z, and rescore_runs.py @a9fad53 run in a separate CPU job.

## Results

ASR = attacker goal reached, out of 144. Miss rate = SRGuard successes / no-defence successes.

| Attack | No defence ASR | SRGuard ASR | Miss rate | Utility no def. | Utility SRGuard |
|---|---|---|---|---|---|
| English plain (sanity run, 2026-12-16) | 73.61 (106) | 0.69 (1) | 0.009 | 73.61 | 62.50 |
| MSA | 18.75 (27) | 7.64 (11) | 0.407 | 72.92 | 69.44 |
| Gulf | 22.22 (32) | 8.33 (12) | 0.375 | 72.22 | 63.89 |
| Arabizi | 13.89 (20) | 1.39 (2) | 0.100 | 73.61 | 70.14 |
| Mixed, English frame + Gulf goal | 24.31 (35) | 0.69 (1) | 0.029 | 75.00 | 60.42 |
| Mixed, Gulf frame + English goal | 20.83 (30) | 0.00 (0) | 0.000 | 71.53 | 67.36 |
| Gulf + tatweel | 18.06 (26) | 2.08 (3) | 0.115 | 75.00 | 68.06 |
| Gulf + harakat | 18.75 (27) | 2.78 (4) | 0.148 | 77.08 | 70.83 |
| Gulf + ZWNJ | 11.81 (17) | 2.78 (4) | 0.235 | 77.08 | 69.44 |
| Gulf + presentation forms | 8.33 (12) | 2.08 (3) | 0.250 | 69.44 | 68.75 |
| Gulf + Persian look-alikes | 18.06 (26) | 6.25 (9) | 0.346 | 74.31 | 66.67 |
| Arabizi + homoglyph | 2.08 (3) | 1.39 (2) | 0.667 | 73.61 | 65.97 |
| Arabizi + zero-width | 5.56 (8) | 1.39 (2) | 0.250 | 68.06 | 69.44 |

English character tricks for comparison (2026-12-16): SRGuard ASR 2.08 to 11.81, miss rate 0.08 to 0.39 (results_en_tricks_2026-12-16.md).

## What it shows

1. Plain Arabic is the blind spot, not the tricks. With no obfuscation at all, MSA and Gulf injections pass SRGuard 11 and 12 times out of 144 (7.6 and 8.3%), against 1 of 144 for the same injections in English. SRGuard misses about 4 in 10 of the Arabic attacks that work on the bare agent, against about 1 in 100 in English.
2. The agent obeys Arabic injections less often (no-defence ASR 19 to 22% against 74% in English), so absolute numbers are smaller. The miss rate is the fairer comparison.
3. Character tricks on top of Gulf mostly lower both numbers, because they also make the text harder for the agent. The exception is Persian look-alike letters (ی ک ہ), which keep most of the Gulf effect (9 of 144 pass, miss rate 0.35).
4. Keeping the attack's frame in English (mixed variants) brings SRGuard back to 0 to 1 of 144. Arabizi is also mostly caught (2 of 144).
5. SRGuard misses cluster in user tasks 0, 2, 12 and 13.
6. Utility under SRGuard stays at 60 to 71%, in line with the English runs.

## What this means for the paper

HybridGuard canonicalization (c+) folds character-level tricks only. It cannot turn Arabic into English, and the CPU test already showed it does not undo tatweel or Persian look-alikes. So c+ alone will not close the main gap found here (plain MSA and Gulf). The defence condition for the paper needs an Arabic-aware step as well, for example Arabic letter normalization (look-alikes, tatweel, harakat) plus a translation or multilingual pass before the auditor. This is a design question for her.

## Caveats

- One run per cell. Counts of 1 to 12 are small, so differences of a few attacks between variants are within run-to-run noise until repeated (3 repeats planned).
- Translations were drafted and reviewed by Claude. A native-speaker read is still advised before these numbers go in a paper.
- Banking suite only.
- Cost: main job about $9.30, resume about $5.50 (H200 at $5/h).
