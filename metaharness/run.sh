#!/usr/bin/env bash
# Meta-Harness on τ² retail (launches `claude --dangerously-skip-permissions`, so run it yourself):
#   bash metaharness/run.sh                      # run r1: base + 20 proposals, 30 train tasks x 2 rollouts (~20 h)
#   bash metaharness/run.sh --iterations 5       # fewer proposals; rerunning resumes (same --run)
#   bash metaharness/run.sh --run r2 --k 1       # another run; all flags: meta_harness.py --help
# Executor: vLLM (start it first). User simulator: Claude Sonnet via archive-slm's claude_user_proxy (as GEPA retail).
# Proposer: claude -p --model opus --effort medium (CLAUDE_PROPOSER_EFFORT), waits out usage limits.
# Run dir (proposer workspace): $REPO_DIR/results/tau2_retail/local-agent_default/metaharness/<run>/
set -uo pipefail
MH="$(cd "$(dirname "$0")" && pwd)"
. "$MH/../archive-slm/scripts/env.sh"
LOGD="$MH/logs"; mkdir -p "$LOGD"; LOG="$LOGD/mh-$(date +%Y%m%d-%H%M%S).log"
if [[ -n "${MH_STUB_DIR:-}" ]]; then   # plumbing test: env.sh put ~/.local/bin first, so put the stub back in front
  export PATH="$MH_STUB_DIR:$PATH"
  [[ "$(command -v claude)" == "$MH_STUB_DIR/claude" ]] || { echo "STOP: claude is not the stub"; exit 1; }
fi
cd "$REPO_DIR" || exit 1
command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
curl -sf -m 10 "$(grep ^VLLM_BASE_URL .env | cut -d= -f2-)/models" >/dev/null || { echo "vLLM not reachable: start it first"; exit 1; }
export CLAUDE_USER_BIN="${CLAUDE_USER_BIN:-$(command -v claude)}"
. "$HARNESS_DIR/scripts/lib_claude_user.sh"
claude_user_on >> "$LOG" 2>&1 || { tail -3 "$LOG"; exit 1; }   # not in a pipe: its EXIT trap restores .env
tail -1 "$LOG"
echo "log: $LOG"
.venv/bin/python -u "$MH/meta_harness.py" "$@" 2>&1 | tee -a "$LOG"
