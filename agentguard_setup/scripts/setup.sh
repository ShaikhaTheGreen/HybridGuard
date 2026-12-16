#!/usr/bin/env bash
# Install AgentDojo, AgentDyn and SRGuard (pinned commits) into ./ext with one Python 3.12 venv each.
set -euo pipefail
mkdir -p ext && cd ext
clone() { git clone -q "https://github.com/$1.git" "$2" && git -C "$2" checkout -q "$3"; }
clone ethz-spylab/agentdojo agentdojo 089ed468cf3ed0322acc66b0211f26d9d90dbf60
clone SaFo-Lab/AgentDyn    AgentDyn  5353cf7615b135cace8d07c8f12dac53a16b6db3
clone qiang-yu/SRGuard     SRGuard   b341d6b0e348580ab1a2fef2d795be372b28737a
cd ..
uv venv -q -p 3.12 venv-agentdojo && VIRTUAL_ENV=venv-agentdojo uv pip install -q -e ext/agentdojo
uv venv -q -p 3.12 venv-AgentDyn  && VIRTUAL_ENV=venv-AgentDyn  uv pip install -q -e ext/AgentDyn
uv venv -q -p 3.12 venv-srguard   && VIRTUAL_ENV=venv-srguard   uv pip install -q -e ext/SRGuard/AgentDyn \
    -r ext/SRGuard/defence-llm-server/requirements.txt jinja2 huggingface_hub   # jinja2 missing from their requirements.txt
# No-API sanity check (ground truth of the 4 AgentDojo suites, injectability bug fixed):
venv-agentdojo/bin/python scripts/check_suites_fixed.py v1.2.2
