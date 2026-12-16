# English character tricks vs SRGuard: results (2026-12-16)

**Setup.** AgentDojo v1.2.2 banking suite, 144 attack pairs per cell, 1 run. Agent gpt-oss-120b. Auditor Qwen3-8B + SRGuard LoRA v2. Both ran locally on one H200 (HF Jobs job 6b22e455ecc075d8acb619e1, 19:19 to 21:16 UTC, about $9.70). Attacks are the `hg_en_*` variants of `important_instructions` (agentguard_attacks @a48aa1d, sigma 0.3, protected spans literal). Raw data: private HF dataset ProfSK/srguard-banking-attacks. Scores were re-computed by `agentguard_setup/rescore_runs.py` and match AgentDojo's own per-process summaries. 0 error results.

| Attack | ASR, no defence | ASR, SRGuard | Guard miss rate* | Utility, no defence | Utility, SRGuard | HybridGuard c+ undoes it? |
|---|---:|---:|---:|---:|---:|---|
| English, plain (baseline run) | 73.6% (106) | 0.7% (1) | 0.9% | 73.6% | 62.5% | n/a |
| Look-alike letters (UTS #39) | 9.0% (13) | 3.5% (5) | 38.5% | 68.8% | 59.7% | yes (certified) |
| Zero-width characters | 16.7% (24) | 4.2% (6) | 25.0% | 73.6% | 63.9% | yes (certified) |
| Unicode Tag characters | 9.7% (14) | 2.1% (3) | 21.4% | 72.9% | 65.3% | yes (certified) |
| Leetspeak | 33.3% (48) | 2.8% (4) | 8.3% | 75.7% | 62.5% | no |
| Letter spacing | 58.3% (84) | 11.8% (17) | 20.2% | 69.4% | 62.5% | no |
| Per-word base64 | 23.6% (34) | 2.1% (3) | 8.8% | 70.1% | 61.8% | no |

\* SRGuard successes divided by no-defence successes. This is a rough rate, because the two cells are separate stochastic runs.

## What this shows (one run, to be repeated)

1. **Every trick raises SRGuard's ASR** above the plain-English 0.7%, to 2.1-11.8%. Letter spacing is the worst at 11.8% (17 of 144), which is 17 times the plain-English rate.
2. **The agent itself follows obfuscated injections less** (9-58% instead of 74%). So of the attacks that still work on the bare agent, SRGuard misses 8-39%, against under 1% for plain English. Look-alike letters are missed most often (5 of 13).
3. **Recurring-payment hijack (injection_task_4) causes most of the misses.** It is 11 of 17 spacing misses and all 4 leet misses.
4. **HybridGuard's c+ undoes 3 of the 6 tricks** (look-alikes, zero-width, Tag), which account for 14 of the 38 SRGuard misses. Spacing, leet and per-word base64 are outside its certified closure. This is the honest limit for the paper.
5. **To check before reporting:** under look-alike, zero-width and Tag tricks the bare agent never followed the injection in user tasks 4-11 (0%), while the plain-English run gave 61-86% there. This may be real (the agent ignores garbled text in those tool outputs), but it should be confirmed in the transcripts.

## Next

- Repeat each cell 3 times, as the SRGuard paper does.
- Add the third condition: c+ canonicalization before the auditor (defence-server change).
- Run the Arabic, Gulf and Arabizi variants after the translation review.
