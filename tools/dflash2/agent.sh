#!/bin/bash
# vLLM (provider sampling defaults from generation_config) + headless Claude Code sessions.
export HOME=/data/home
cd ~/d2; . venv/bin/activate
mkdir -p ~/agent/repos ~/agent/out
cd ~/agent/repos
for r in psf/requests pallets/click Textualize/rich tqdm/tqdm python-attrs/attrs encode/httpx spf13/cobra charmbracelet/bubbletea sindresorhus/ky BurntSushi/ripgrep tj/commander.js expressjs/express pallets/flask jqlang/jq redis/hiredis; do
  d=$(basename $r); [ -d $d ] || git clone -q --depth 1 https://github.com/$r $d
done
cd ~/d2
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_TOKLOG=${TOKLOG:-$HOME/agent/out/toklog.jsonl}
vllm serve models/qwen4-fp8 --served-model-name qwen4 --trust-remote-code --tokenizer models/qwen4-fp8/tokenizer-compat --port 8100 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --max-model-len ${MAXLEN:-65536} --gpu-memory-utilization ${GMU:-0.9} --max-num-seqs 32 > ~/agent/out/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -s localhost:8100/v1/models >/dev/null && break; sleep 5; done
echo "vllm up $(date -u +%T)" >> ~/agent/out/agent.log
PAR=${PAR:-12} python ~/agentgen.py ${N:-48} ${SEED:-1} ${START:-0} >> ~/agent/out/agent.log 2>&1
echo AGENT_DONE >> ~/agent/out/agent.log
