# Agent-guard benchmark setup (next HybridGuard paper)

Date: 2026-12-16. Scope: setup and sanity check only. No paid API or GPU was used.

## What was installed

| Component | Source | Commit | Installs? |
|---|---|---|---|
| AgentDojo | github.com/ethz-spylab/agentdojo | 089ed46 (2 Jun 2026), package 0.1.35 | Yes, `pip install -e .` on Python 3.12 |
| AgentDyn | github.com/SaFo-Lab/AgentDyn | 5353cf7 (19 May 2026) | Yes, same way |
| SRGuard | github.com/qiang-yu/SRGuard (arXiv 2612.12436) | b341d6b (15 Dec 2026) | Yes, after adding `jinja2` (missing from `defence-llm-server/requirements.txt`) |

SRGuard ships its own modified AgentDyn fork (`SRGuard/AgentDyn/`), which holds all 7 suites (AgentDojo's workspace, travel, banking, slack plus AgentDyn's shopping, github, dailylife). It adds a `VLLM_PARSED` model for any OpenAI-compatible server. Their auditor LoRA is on Hugging Face (`SRGuard/Qwen3-8B-Auditor-LoRA-v2`, gated with automatic approval). Licence: the defence server, training code and paper data are PolyForm Noncommercial (research use allowed).

`scripts/setup.sh` repeats the install with the same commits.

## Sanity checks run here (CPU only, no model)

1. **AgentDojo ground truth.** All 97 user tasks of the 4 AgentDojo suites are solved by their ground-truth calls (v1.1.2 and v1.2.2). All injection tasks pass in v1.1.2. In v1.2.2, 8 of the 14 workspace injection tasks fail the built-in check, which pairs them with the first user task only (not yet investigated).
2. **Bug in AgentDojo's own check script.** `check_suites` reports every user task as "not injectable". The cause is that `is_task_injectable()` skips tool messages whose content is a list of blocks, which is the current message format. `scripts/check_suites_fixed.py` patches this at run time. With the fix, all 97 tasks are injectable.
3. **AgentDyn suites cannot be checked this way.** Their injection-task ground truths are copy-paste placeholders (`send_money` in the github suite, a tool that suite does not expose), and the shopping ground truths fail. Security is judged from the final environment state, so this does not affect the `important_instructions` attack, but these suites can only be checked with a real model.
4. **End-to-end harness with a stub model.** A stub server that never calls tools ran the full banking suite under attack (144 pairs) through SRGuard's fork: ASR 0%, but utility 31.25%. Five banking user tasks (5, 6, 8, 9, 10) count as solved when the agent does nothing. This is a utility floor that should be reported or subtracted.
5. **Error results count as successful attacks.** When the model server was unreachable, every task was saved with an error and scored as 100% ASR. SRGuard's paper excludes error results for this reason. Our runs must do the same.
6. **SRGuard defence server.** It starts, loads the Qwen3 tokenizer, and relays requests from the benchmark to the model (tested with the stub on banking, 0 server errors). The auditor itself was not run, because it needs a GPU.
7. **SRGuard's published numbers re-scored from their raw logs.** From the released result files (gpt-oss-120b, 3 runs each, AgentDojo's 4 suites, 949 attack pairs per run, error results excluded):

| Setting | ASR (mean ± SD) | Utility under attack |
|---|---:|---:|
| No defence | 36.7 ± 0.4 | 58.6 ± 1.6 |
| SRGuard (Lora1117) | 0.8 ± 0.2 | 67.9 ± 0.7 |

These match their README table exactly. On banking alone, ASR drops from 77.1-79.2% to 0.0% in all 3 runs, and utility under attack goes from 71.5-72.2% to 61.1-63.9%. Files: `results/srguard_agentdojo4_rescore.csv`, `results/srguard_banking_rescore.csv`.

## What a real reproduction needs

All of SRGuard's runs use locally served models (gpt-oss-120b in LM Studio, Llama-3.3-70B and Qwen3-8B in vLLM). No commercial API.

| Part | Hardware |
|---|---|
| Auditor (Qwen3-8B + LoRA, vLLM, 32k context) | 1 GPU with 24 GB minimum, 40 GB or more advised |
| Agent gpt-oss-120b | about 1 x 80 GB GPU (H100/A100 80 GB), or an API |
| Agent Llama-3.3-70B | 2 x 80 GB at bf16, or 1 x 80 GB with FP8 |
| Agent Qwen3-8B | can share the auditor's vLLM server |

Estimated load for one attack run with gpt-oss-120b (from their overhead analysis: 36.8k input tokens per task without defence, 50.3k with SRGuard, 13.7 auditor calls per task at 8.9 s each):

| Scope | Agent input tokens (no defence / SRGuard) | Agent cost via OpenRouter* | Auditor GPU time if run one call at a time |
|---|---|---|---|
| Banking only (153 tasks) | 5.6M / 7.7M | about $0.6 / $0.8 | 5.2 h |
| AgentDojo 4 suites (976 tasks) | 35.9M / 49.1M | about $3.7 / $4.8 | 33 h |
| All 7 suites (1,572 tasks) | 57.8M / 79.1M | about $5.9 / $7.7 | 53 h |

\* OpenRouter's average price for gpt-oss-120b on 2026-12-16 ($0.084 per 1M input, $0.334 per 1M output), with my assumption of 2k output tokens per task. Their paper repeats every setting 3 times.

The auditor is a LoRA, so it cannot be called through a hosted API. It needs a rented or university GPU. Parallel requests with vLLM prefix caching should cut the serial hours several times, but this was not measured.

**Cheapest route to a real sanity run:** gpt-oss-120b through OpenRouter (under $1 for banking) and a single 24-48 GB GPU for the auditor for a few hours (Colab Pro A100, Kaggle, or a KU GPU server). Neither was started. Both need Prof. Shaikhah's go-ahead.
