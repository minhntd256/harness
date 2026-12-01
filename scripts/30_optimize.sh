#!/usr/bin/env bash
# Optimise the τ² airline harness with GEPA (paper 2607.08938). The executor is local vLLM and the proposer is `claude -p`.
# Only TRAIN tasks are used (data/tau2_airline.json, the first max_examples entries are train, split by train_ratio).
# Run it YOURSELF in WSL, because it launches `claude --dangerously-skip-permissions`:
#   smoke:  bash /mnt/d/Harness/scripts/30_optimize.sh smoke     (same 20 tasks as full, budget $3 ≈ 1-2 proposals; `full` afterwards resumes it)
#   full:   bash /mnt/d/Harness/scripts/30_optimize.sh full      (20 train tasks: 10 train/10 val, budget $20)
# The best harness lands in results/tau2_airline/local-agent_default/gepa/<tag>/.../best_config.py.
# Rerunning the same command with the same tag resumes where it stopped.
set -uo pipefail
PROFILE="${1:?smoke|full}"
case "$PROFILE" in
  smoke) N=20; BUDGET=3;  TAG=seed1 ;;
  full)  N=20; BUDGET=20; TAG=seed1 ;;
  *) echo "profile: smoke|full"; exit 2 ;;
esac
export PATH=$HOME/.local/bin:$PATH OPENHANDS_SUPPRESS_BANNER=1 UID
# resume unpickles gepa_state.bin, which holds tau2 objects -> tau2 must be importable up front
export PYTHONPATH="$HOME/harness-work/tau2-bench/src${PYTHONPATH:+:$PYTHONPATH}"
export CLAUDE_PROPOSER_EFFORT="${CLAUDE_PROPOSER_EFFORT:-medium}"
REPO=~/slm-harness-adaptation; LOGD=/mnt/d/Harness/logs; mkdir -p "$LOGD"
LOG="$LOGD/optimize-$PROFILE-$(date +%Y%m%d-%H%M%S).log"
cd "$REPO" || exit 1
command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
curl -sf -m 10 "$(grep ^VLLM_BASE_URL .env | cut -d= -f2-)/models" >/dev/null || { echo "vLLM not reachable: start it first"; exit 1; }
echo "[$(date +%T)] optimise $PROFILE: train examples=$N budget=\$$BUDGET proposer=claude-cli-opus effort=$CLAUDE_PROPOSER_EFFORT" | tee -a "$LOG"
.venv/bin/python -W ignore -m src.gepa_optimize --config tasks/tau2_airline/gepa_optimize.yaml \
  --model_name local-agent --reflection_lm claude-cli-opus --max_examples "$N" --train_ratio 0.5 \
  --max_cost "$BUDGET" --run_dir "results/tau2_airline/local-agent_default/gepa/$TAG" 2>&1 | tee -a "$LOG"
echo "[$(date +%T)] done. Log: $LOG"
find "results/tau2_airline/local-agent_default/gepa/$TAG" -name best_config.py 2>/dev/null | tee -a "$LOG"
