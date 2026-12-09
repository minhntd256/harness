#!/usr/bin/env bash
# Overnight retail chain (run it yourself, it launches claude):  bash scripts/33_overnight_retail.sh
#  1. wait for a running Claude-user eval (22_eval_claude_user.sh, e.g. the retail baseline), if any
#  2. plumbing test of the retail profile (91_plumbing_retail.sh); stop if it crashes
#  3. GEPA optimisation, profile retail (Claude user simulator)
#  4. evaluate the best harness on the 40 retail test tasks × 3 with the Claude user simulator
set -uo pipefail
. "$(dirname "$0")/env.sh"
S="$HARNESS_DIR/scripts"; LOG="$LOGD/overnight-retail-$(date +%Y%m%d-%H%M%S).log"
say() { echo "[$(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
G=results/tau2_retail/local-agent_default/gepa
cd "$REPO_DIR" || exit 1

say "1. waiting for a running Claude-user eval to finish"
while pgrep -f "22_eval_claude_user.sh" >/dev/null; do sleep 60; done
say "2. retail plumbing test (stub proposer, real Claude user)"
bash "$S/91_plumbing_retail.sh" 2>&1 | tee -a "$LOG"
grep -q "^rc=0 " "$LOG" || { say "STOP: plumbing test failed (see logs/plumbing-retail.log)"; exit 1; }

say "3. optimisation, profile retail"
bash "$S/30_optimize.sh" retail >> "$LOG" 2>&1
BEST="$G/cu_v2_seed1/shared/config/best_config.py"
[[ -f "$BEST" ]] || { say "STOP: no $BEST after optimisation"; exit 1; }
mkdir -p "$G/cu_v2_seed1/eval"; cp "$BEST" "$G/cu_v2_seed1/eval/retailbest.py"

say "4. test eval of the best harness (40 tasks x 3, Claude user)"
DOMAIN=retail bash "$S/22_eval_claude_user.sh" "cu_t900:$G/cu_v2_seed1/eval/retailbest.py" 2>&1 | tail -4 | tee -a "$LOG"
say "all done. log: $LOG"
