#!/usr/bin/env bash
# Optimise a τ² harness with GEPA (paper 2607.08938). The executor is local vLLM and the proposer is `claude -p`.
# Only TRAIN tasks are used; the test tasks never take part.
# Launches `claude --dangerously-skip-permissions` (headless, edits only its GEPA workspace), so run it yourself:
#   retail: bash scripts/30_optimize.sh retail    τ² retail, CLAUDE as the user simulator (claude_user_proxy.py),
#           15 reflection + 15 val tasks × 2 rollouts, max_time 900 s, 6 parallel rollouts, budget $20.
#   v2:     bash scripts/30_optimize.sh v2        airline, same split/settings, vLLM user simulator. Needs patch 006.
#   full:   bash scripts/30_optimize.sh full      (first airline run, seed1) 10 train / 10 val × 1 rollout, 600 s, $20
#   smoke:  bash scripts/30_optimize.sh smoke     same as full with budget $3; `full` afterwards resumes it
# Budget is the notional $ that `claude -p` reports for the proposer; real usage counts against your Claude
# subscription limits (with the retail profile the user simulator uses the same subscription).
# The best harness lands in $REPO_DIR/results/tau2_<domain>/local-agent_default/gepa/<tag>/shared/config/best_config.py.
# Rerunning the same command resumes where it stopped (the cost counter restarts from $0).
set -uo pipefail
. "$(dirname "$0")/env.sh"
PROFILE="${1:?retail|v2|full|smoke}"
DOMAIN=airline; CLAUDE_USER=0; EXTRA=()
case "$PROFILE" in
  smoke)  N=20; RATIO=0.5; BUDGET=3;  TAG=seed1 ;;
  full)   N=20; RATIO=0.5; BUDGET=20; TAG=seed1 ;;
  v2)     N=45; RATIO=0.3343; BUDGET=20; TAG=v2_seed1; EXTRA=(--max_time 900 --agent_batch_size 6) ;;
  retail) N=45; RATIO=0.3343; BUDGET=20; TAG=cu_v2_seed1; DOMAIN=retail; CLAUDE_USER=1
          EXTRA=(--max_time 900 --agent_batch_size 6) ;;
  *) echo "profile: retail|v2|full|smoke"; exit 2 ;;
esac
T="tasks/tau2_$DOMAIN"; CONFIG="$T/gepa_optimize.yaml"
export CLAUDE_PROPOSER_EFFORT="${CLAUDE_PROPOSER_EFFORT:-medium}"
LOG="$LOGD/optimize-$PROFILE-$(date +%Y%m%d-%H%M%S).log"
cd "$REPO_DIR" || exit 1
command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
curl -sf -m 10 "$(grep ^VLLM_BASE_URL .env | cut -d= -f2-)/models" >/dev/null || { echo "vLLM not reachable: start it first"; exit 1; }
if [[ "$PROFILE" == v2 || "$PROFILE" == retail ]]; then
  grep -q "local patch 006" src/optimize/adapter.py || { echo "patch 006 missing: rerun setup.sh"; exit 1; }
  .venv/bin/python "$HARNESS_DIR/scripts/11_make_gepa_v2_data.py" "data/tau2_$DOMAIN.json" "data/tau2_${DOMAIN}_v2.json" 2
  CONFIG="$T/gepa_v2.yaml"
  sed "s#^data_path:.*#data_path: \"data/tau2_${DOMAIN}_v2.json\"#" "$T/gepa_optimize.yaml" > "$CONFIG"
fi
if [[ "$CLAUDE_USER" == 1 ]]; then
  . "$HARNESS_DIR/scripts/lib_claude_user.sh"
  claude_user_on >> "$LOG" 2>&1 || { tail -3 "$LOG"; exit 1; }   # not in a pipe: the trap and exports must stay here
  tail -1 "$LOG"
fi
echo "[$(date +%T)] optimise $PROFILE ($DOMAIN): examples=$N ratio=$RATIO budget=\$$BUDGET ${EXTRA[*]} proposer=claude-cli-opus effort=$CLAUDE_PROPOSER_EFFORT" | tee -a "$LOG"
.venv/bin/python -W ignore -m src.gepa_optimize --config "$CONFIG" \
  --model_name local-agent --reflection_lm claude-cli-opus --max_examples "$N" --train_ratio "$RATIO" \
  --max_cost "$BUDGET" "${EXTRA[@]}" --run_dir "results/tau2_$DOMAIN/local-agent_default/gepa/$TAG" 2>&1 | tee -a "$LOG"
echo "[$(date +%T)] done. Log: $LOG"
find "results/tau2_$DOMAIN/local-agent_default/gepa/$TAG" -name best_config.py 2>/dev/null | tee -a "$LOG"
if [[ "$CLAUDE_USER" == 1 && -s "$CLAUDE_USER_QUOTA_FLAG" ]]; then
  echo "WARNING: the Claude user simulator hit a usage limit; affected rollouts scored 0 (see $CLAUDE_USER_QUOTA_FLAG)" | tee -a "$LOG"
fi
