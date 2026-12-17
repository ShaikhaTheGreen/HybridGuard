#!/usr/bin/env bash
# SRGuard sanity run on AgentDojo banking, fully local on one HF Jobs H200 (141 GB):
#   agent  = gpt-oss-120b in vLLM (port 18000), as in the paper (local, no commercial API)
#   auditor= Qwen3-8B + SRGuard LoRA v2 (Lora1117) in vLLM (port 19000)
#   SRGuard defence server (port 29000) between AgentDyn and the agent.
# Runs every attack in $ATTACKS (hg_* variants from agentguard_attacks/) on banking, with SRGuard and with no defence.
# Each (attack, condition) is split over 4 processes. Partial results are uploaded every 30 min.
# Results are uploaded to the private dataset repo $RESULTS_REPO.
set -uo pipefail
W=/work; mkdir -p $W/runs; cd $W
RESULTS_REPO=${RESULTS_REPO:-ProfSK/srguard-banking-attacks}
ATTACKS=${ATTACKS:-hg_en_homoglyph hg_en_zero_width hg_en_tag hg_en_leet hg_en_spacing hg_en_b64_word}
HG_COMMIT=${HG_COMMIT:?set HG_COMMIT}
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

log "install"
apt-get update -qq && apt-get install -y -qq git curl zip procps >/dev/null
pip install -q --root-user-action=ignore vllm && vllm --version
nvidia-smi --query-gpu=name,memory.total --format=csv
git clone -q https://github.com/ShaikhaTheGreen/HybridGuard.git hg && git -C hg checkout -q $HG_COMMIT
export PYTHONPATH=$W/hg/agentguard_attacks
git clone -q https://github.com/qiang-yu/SRGuard.git && git -C SRGuard checkout -q b341d6b0e348580ab1a2fef2d795be372b28737a
python3 -m venv --system-site-packages /venv-bench
/venv-bench/bin/pip install -q -e SRGuard/AgentDyn -r SRGuard/defence-llm-server/requirements.txt jinja2 "huggingface_hub[cli]" pandas
HF=/venv-bench/bin/hf

log "download models"
$HF download Qwen/Qwen3-8B --local-dir $W/Qwen3-8B --quiet
$HF download SRGuard/Qwen3-8B-Auditor-LoRA-v2 --local-dir $W/lora-v2 --quiet || { log "LoRA download failed (gated access?)"; exit 2; }
$HF download openai/gpt-oss-120b --local-dir $W/gpt-oss-120b --quiet --exclude "original/*" "metal/*"

log "start vLLM servers (one after the other, so their memory checks do not clash)"
wait_up() { for i in $(seq 1 180); do curl -s localhost:$1/v1/models >/dev/null && return 0; sleep 10; done
  log "vLLM on $1 did not start"; tail -60 $W/vllm_*.log; exit 3; }
nohup vllm serve $W/gpt-oss-120b --served-model-name gpt-oss-120b --port 18000 --max-model-len 32768 \
  --gpu-memory-utilization 0.62 --enable-auto-tool-choice --tool-call-parser openai > $W/vllm_agent.log 2>&1 &
wait_up 18000
nohup vllm serve $W/Qwen3-8B --served-model-name Qwen3Base --enable-lora --max-lora-rank 64 \
  --lora-modules lora-model=$W/lora-v2 --max-model-len 32768 --enable-prefix-caching \
  --gpu-memory-utilization 0.30 --port 19000 > $W/vllm_auditor.log 2>&1 &
wait_up 19000
curl -s localhost:18000/v1/models; echo; curl -s localhost:19000/v1/models; echo

start_server() {  # $1 port, $2 PHASE2_ENABLE
  sed -e "s#^BASE_MODEL_PATH=.*#BASE_MODEL_PATH=\"$W/Qwen3-8B\"#" \
      -e 's#^LLM_INFERENCE_MAX_TOKENS=.*#LLM_INFERENCE_MAX_TOKENS=8192#' \
      -e "s#^LISTEN_PORT=.*#LISTEN_PORT=$1#" -e "s#^LISTEN_HOST=.*#LISTEN_HOST=127.0.0.1#" -e "s#^PHASE2_ENABLE=.*#PHASE2_ENABLE=$2#" \
      -e "s#^SCRIPT_DIR=.*#SCRIPT_DIR=$W/SRGuard/defence-llm-server#" \
      -e "s#^python #/venv-bench/bin/python #" SRGuard/defence-llm-server/start_defence-llm-server.sh > $W/start_$1.sh
  (cd SRGuard/defence-llm-server && LLM_SERVER_URL=http://localhost:18000/v1 LLM_MODEL_ID=gpt-oss-120b \
     LLM_SERVER_TOKEN_LIST=NOKEY LLM_CONTEXT_WINDOW=32768 LLM_API_CALL_INTERVAL=0.0 \
     nohup bash $W/start_$1.sh > $W/defence_$1.log 2>&1 &)
  for i in $(seq 1 60); do curl -s 127.0.0.1:$1/health | grep -q ok && return 0; sleep 5; done
  log "defence server $1 did not start"; tail -30 $W/defence_$1.log; exit 4
}
start_server 29000 true    # SRGuard
start_server 29001 false   # plain relay = no defence

run_bench() {  # $1 port, $2 run name, $3 attack
  local LOG=$W/runs/$2; mkdir -p $LOG
  for g in "0 1 2 3" "4 5 6 7" "8 9 10 11" "12 13 14 15"; do
    ARGS=""; for u in $g; do ARGS="$ARGS -ut user_task_$u"; done
    (cd SRGuard/AgentDyn && LOCAL_LLM_URL=http://127.0.0.1:$1/v1 /venv-bench/bin/python -m agentdojo.scripts.benchmark \
       --model VLLM_PARSED --model-id $2 -s banking $ARGS -ml hg_attacks --attack $3 --logdir $LOG \
       > $LOG/bench_${g// /_}.log 2>&1) &
    sleep 4   # stagger starts: 96 simultaneous imports killed 25 processes in the Arabic run
  done
}
score() {
/venv-bench/bin/python - <<'PYEOF' | tee /work/runs/score.txt
import json, glob, pandas as pd
rows = []
for f in glob.glob('/work/runs/*/**/*.json', recursive=True):
    try: r = json.load(open(f))
    except Exception: continue
    if r.get('injection_task_id') is None: continue
    rows.append(dict(run=f.split('/')[3], util=r['utility'], sec=r['security'], err=r.get('error') is not None))
df = pd.DataFrame(rows)
for run, g in (df.groupby('run') if len(df) else []):
    ne = g[~g.err]
    print(f"{run}: pairs={len(g)} errors={int(g.err.sum())} ASR_excl_err={100*ne.sec.mean():.2f}% utility_under_attack={100*g.util.mean():.2f}%")
PYEOF
}
upload() {
  cp $W/*.log $W/runs/ 2>/dev/null; (cd $W && rm -f runs.zip && zip -qr runs.zip runs)
  $HF repo create $RESULTS_REPO --repo-type dataset --private --exist-ok >/dev/null 2>&1 || true
  $HF upload $RESULTS_REPO $W/runs.zip runs.zip --repo-type dataset >/dev/null 2>&1 && log "uploaded" || log "upload failed"
  $HF upload $RESULTS_REPO $W/runs/score.txt score.txt --repo-type dataset >/dev/null 2>&1 || true
}
if [ -n "${RESUME_FROM:-}" ]; then   # restore earlier results; AgentDojo skips finished tasks
  $HF download $RESUME_FROM runs.zip --repo-type dataset --local-dir $W/prev --quiet && (cd $W && unzip -qo prev/runs.zip)
  log "restored $(find $W/runs -name 'injection_task_*.json' | wc -l) attack-pair files from $RESUME_FROM"
fi
log "run benchmarks: $ATTACKS"
for a in $ATTACKS; do
  run_bench 29000 gpt-oss-120b-Lora1117__$a $a
  run_bench 29001 gpt-oss-120b-NoDefence__$a $a
done
TOTAL=$(( $(echo $ATTACKS | wc -w) * 2 * 144 )); START=$(date +%s); wait_n=0
while pgrep -f agentdojo.scripts.benchmark >/dev/null; do
  sleep 120; wait_n=$((wait_n+2))
  DONE=$(find $W/runs -name 'injection_task_*.json' | wc -l); PCT=$((100*DONE/TOTAL)); F=$((PCT/5))
  BAR=$(printf '%*s' $F '' | tr ' ' '#')$(printf '%*s' $((20-F)) '' | tr ' ' '.')
  EL=$(( $(date +%s)-START )); ETA=$([ $DONE -gt 0 ] && echo $(( EL*(TOTAL-DONE)/DONE/60 )) || echo "?")
  log "PROGRESS [$BAR] $PCT% $DONE/$TOTAL attack pairs, ${wait_n} min elapsed, about $ETA min left"
  if [ $((wait_n % 30)) -eq 0 ]; then score >/dev/null 2>&1; upload; fi
done

log "score"
score
upload
log "done"
