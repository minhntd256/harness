#!/usr/bin/env bash
# Run + score one harness on the τ² airline TEST split (20 tasks × N rollouts). Executor only, no Claude.
# Usage:  bash scripts/20_eval_harness.sh <rollout_version> [agent_file] [n_responses=3]
#   base harness:      20_eval_harness.sh base_test
#   optimised harness: 20_eval_harness.sh opt_test results/tau2_airline/local-agent_default/gepa/seed1/shared/config/best_config.py
# agent_file is relative to the upstream repo dir. Prints PASS rate; logs in logs/.
set -uo pipefail
. "$(dirname "$0")/env.sh"
VER="${1:?rollout_version}"; AGENT="${2:-}"; N="${3:-3}"; DOMAIN="${DOMAIN:-airline}"   # DOMAIN=retail: 40 test tasks
LOG="$LOGD/eval-$DOMAIN-$VER-$(date +%Y%m%d-%H%M%S).log"
cd "$REPO_DIR" || exit 1
args=(--config "tasks/tau2_$DOMAIN/run_test.yaml" --model_name local-agent --rollout_version "$VER" --n_responses "$N")
[[ -n "$AGENT" ]] && args+=(--agent_file "$AGENT")
[[ -n "${MAX_EXAMPLES:-}" ]] && args+=(--max_examples "$MAX_EXAMPLES")   # smoke tests only
echo "[$(date +%T)] collect $VER agent=${AGENT:-base} n=$N" | tee -a "$LOG"
.venv/bin/python -W ignore -m src.collect "${args[@]}" >> "$LOG" 2>&1 || echo "collect rc=$?" | tee -a "$LOG"
echo "[$(date +%T)] evaluate" | tee -a "$LOG"
.venv/bin/python -W ignore -m src.evaluate "${args[@]}" >> "$LOG" 2>&1 || echo "evaluate rc=$?" | tee -a "$LOG"
RV="$VER"; [[ -n "$AGENT" ]] && RV="${VER}_$(basename "${AGENT%.*}")"
.venv/bin/python "$HARNESS_DIR/scripts/21_summarize.py" "results/tau2_$DOMAIN/local-agent_default/rollouts/$RV" | tee -a "$LOG"
