#!/usr/bin/env bash
# Test evals with CLAUDE as the τ² user simulator (Claude subscription via claude -p; executor still vLLM).
# Starts scripts/claude_user_proxy.py on the docker bridge, points .env's user simulator at it for the duration
# (the original .env is restored on exit), then runs 20_eval_harness.sh for each "<version>[:<agent_file>]".
#   bash scripts/22_eval_claude_user.sh                      # default: cu_base (base) and cu_t900 (v2 best)
#   MAX_EXAMPLES=1 N=1 bash scripts/22_eval_claude_user.sh cu_smoke     # smoke test
#   DOMAIN=retail bash scripts/22_eval_claude_user.sh cu_base           # retail (40 test tasks)
# Env: CLAUDE_USER_MODEL (claude-sonnet-5-5), N (rollouts per task, 3), PORT (8787).
set -uo pipefail
. "$(dirname "$0")/env.sh"
N="${N:-3}"; PORT="${PORT:-8787}"; HOST=172.17.0.1
G=results/tau2_airline/local-agent_default/gepa
RUNS=("$@"); [[ ${#RUNS[@]} -gt 0 ]] || RUNS=("cu_base" "cu_t900:$G/v2_seed1/eval/v2best.py")
STAMP=$(date +%Y%m%d-%H%M%S); LOG="$LOGD/claude-user-$STAMP.log"
export CLAUDE_USER_LOG="$LOGD/claude-user-calls-$STAMP.jsonl" CLAUDE_USER_QUOTA_FLAG="$LOGD/claude-user-quota-$STAMP.txt"
say() { echo "[$(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
cd "$REPO_DIR" || exit 1
command -v claude >/dev/null || { echo "claude CLI not found"; exit 1; }
curl -sf -m 10 "$(grep ^VLLM_BASE_URL .env | cut -d= -f2-)/models" >/dev/null || { echo "vLLM not reachable: start it first"; exit 1; }
grep -q "^TAU2_USER_SIM_MODEL=openai/local-agent" .env || { echo ".env user simulator is not local-agent (left over from a crash? restore .env.vllm-user)"; exit 1; }

cp .env .env.vllm-user
PROXY_PID=
cleanup() { [[ -n "$PROXY_PID" ]] && kill "$PROXY_PID" 2>/dev/null; mv -f .env.vllm-user .env; say "restored .env, stopped proxy"; }
trap cleanup EXIT
trap 'exit 130' INT TERM

.venv/bin/python "$HARNESS_DIR/scripts/claude_user_proxy.py" "$HOST" "$PORT" >> "$LOG" 2>&1 &
PROXY_PID=$!
for _ in $(seq 30); do curl -sf -m 2 "http://$HOST:$PORT/v1/models" >/dev/null && break; sleep 1; done
curl -sf -m 2 "http://$HOST:$PORT/v1/models" >/dev/null || { say "proxy did not start"; exit 1; }
sed -i -e 's#^TAU2_USER_SIM_MODEL=.*#TAU2_USER_SIM_MODEL=openai/claude-user#' \
       -e "s#^TAU2_USER_SIM_LLM_ARGS=.*#TAU2_USER_SIM_LLM_ARGS='{\"api_base\": \"http://$HOST:$PORT/v1\", \"api_key\": \"none\", \"timeout\": 600, \"num_retries\": 1}'#" .env
say "domain=${DOMAIN:-airline} user simulator = ${CLAUDE_USER_MODEL:-claude-sonnet-5-5} via proxy :$PORT; runs: ${RUNS[*]}; n=$N"

for r in "${RUNS[@]}"; do
  ver="${r%%:*}"; agent=""; [[ "$r" == *:* ]] && agent="${r#*:}"
  say "eval $ver agent=${agent:-base}"
  bash "$HARNESS_DIR/scripts/20_eval_harness.sh" "$ver" "$agent" "$N" 2>&1 | tail -2 | tee -a "$LOG"
  [[ -s "$CLAUDE_USER_QUOTA_FLAG" ]] && say "WARNING: Claude usage limit hit during $ver; results are invalid (see $CLAUDE_USER_QUOTA_FLAG)"
done
.venv/bin/python - "$CLAUDE_USER_LOG" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])] if __import__("os").path.exists(sys.argv[1]) else []
ok = [r for r in recs if not r["err"]]
print(f"proxy calls={len(recs)} errors={len(recs) - len(ok)} mean_sec={sum(r['sec'] for r in ok) / max(len(ok), 1):.1f}")
PY
say "done. log: $LOG"
