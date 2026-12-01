#!/usr/bin/env bash
# Optimise the τ² airline harness with GEPA (paper 2607.08938). The executor is local vLLM and the proposer is `claude -p`.
# Only TRAIN tasks are used; the 20 test tasks never take part.
# Launches `claude --dangerously-skip-permissions` (headless, edits only its GEPA workspace), so run it yourself:
#   v2:     bash scripts/30_optimize.sh v2        (recommended) 15 reflection tasks + 15 val tasks × 2 rollouts,
#           max_time 900 s, 6 parallel rollouts, budget $20. Needs patch 006.
#   full:   bash scripts/30_optimize.sh full      (first run, seed1) 10 train / 10 val × 1 rollout, 600 s, budget $20
#   smoke:  bash scripts/30_optimize.sh smoke     same as full with budget $3; `full` afterwards resumes it
# Budget is the notional $ that `claude -p` reports; real usage counts against your Claude subscription limits.
# The best harness lands in $REPO_DIR/results/tau2_airline/local-agent_default/gepa/<tag>/shared/config/best_config.py.
# Rerunning the same command resumes where it stopped (the cost counter restarts from $0).
set -uo pipefail
. "$(dirname "$0")/env.sh"
PROFILE="${1:?v2|full|smoke}"
CONFIG=tasks/tau2_airline/gepa_optimize.yaml; EXTRA=()
case "$PROFILE" in
  smoke) N=20; RATIO=0.5; BUDGET=3;  TAG=seed1 ;;
  full)  N=20; RATIO=0.5; BUDGET=20; TAG=seed1 ;;
  v2)    N=45; RATIO=0.3343; BUDGET=20; TAG=v2_seed1; EXTRA=(--max_time 900 --agent_batch_size 6) ;;
  *) echo "profile: v2|full|smoke"; exit 2 ;;
esac
export CLAUDE_PROPOSER_EFFORT="${CLAUDE_PROPOSER_EFFORT:-medium}"
LOG="$LOGD/optimize-$PROFILE-$(date +%Y%m%d-%H%M%S).log"
cd "$REPO_DIR" || exit 1
command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
curl -sf -m 10 "$(grep ^VLLM_BASE_URL .env | cut -d= -f2-)/models" >/dev/null || { echo "vLLM not reachable: start it first"; exit 1; }
if [[ "$PROFILE" == v2 ]]; then
  grep -q "local patch 006" src/optimize/adapter.py || { echo "patch 006 missing: rerun setup.sh"; exit 1; }
  .venv/bin/python "$HARNESS_DIR/scripts/11_make_gepa_v2_data.py" data/tau2_airline.json data/tau2_airline_v2.json 2
  CONFIG=tasks/tau2_airline/gepa_v2.yaml
  sed 's#^data_path:.*#data_path: "data/tau2_airline_v2.json"#' tasks/tau2_airline/gepa_optimize.yaml > "$CONFIG"
fi
echo "[$(date +%T)] optimise $PROFILE: examples=$N ratio=$RATIO budget=\$$BUDGET ${EXTRA[*]} proposer=claude-cli-opus effort=$CLAUDE_PROPOSER_EFFORT" | tee -a "$LOG"
.venv/bin/python -W ignore -m src.gepa_optimize --config "$CONFIG" \
  --model_name local-agent --reflection_lm claude-cli-opus --max_examples "$N" --train_ratio "$RATIO" \
  --max_cost "$BUDGET" "${EXTRA[@]}" --run_dir "results/tau2_airline/local-agent_default/gepa/$TAG" 2>&1 | tee -a "$LOG"
echo "[$(date +%T)] done. Log: $LOG"
find "results/tau2_airline/local-agent_default/gepa/$TAG" -name best_config.py 2>/dev/null | tee -a "$LOG"
