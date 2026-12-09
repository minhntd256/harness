#!/usr/bin/env bash
# Interactive demo: YOU are the τ² retail customer, chatting in a browser with the local agent (base or optimised
# harness). Same pipeline as the test evals; only the user simulator is replaced by the web page.
#   bash scripts/40_demo_web.sh          # then open http://localhost:8080 in Windows; Ctrl+C here to stop
# Needs vLLM running. While it runs, .env's user simulator points at this demo; the original .env is restored on exit.
# Env: UI_PORT (8080), SIM_PORT (8787), REPLY_SECONDS (270), DEMO_MAX_TIME (3600).
set -uo pipefail
. "$(dirname "$0")/env.sh"
UI_PORT="${UI_PORT:-8080}"; SIM_PORT="${SIM_PORT:-8787}"; SIM_HOST=172.17.0.1
cd "$REPO_DIR" || exit 1
curl -sf -m 10 "$(grep ^VLLM_BASE_URL .env | cut -d= -f2-)/models" >/dev/null || { echo "vLLM not reachable: start it first"; exit 1; }
grep -q "^TAU2_USER_SIM_MODEL=openai/local-agent" .env || { echo ".env user simulator is not local-agent (left over from a crash? restore .env.vllm-user)"; exit 1; }
[[ -f results/tau2_retail/local-agent_default/gepa/cu_v2_seed1/eval/retailbest.py ]] || { echo "optimised harness retailbest.py missing (setup.sh copies it from harnesses/)"; exit 1; }
if curl -s -m 2 "http://$SIM_HOST:$SIM_PORT/v1/models" >/dev/null; then echo "port $SIM_PORT busy (an eval with the Claude user running?)"; exit 1; fi

cp .env .env.vllm-user
PID=
cleanup() {   # demo_web.py stops its running collects on SIGTERM (up to ~25 s), then .env is restored
  trap '' INT TERM   # a second Ctrl+C must not skip the restore
  [[ -n "$PID" ]] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null
  mv -f .env.vllm-user .env; echo "[demo] restored .env"; }
trap cleanup EXIT
trap 'exit 130' INT TERM
sed -i -e 's#^TAU2_USER_SIM_MODEL=.*#TAU2_USER_SIM_MODEL=openai/human-user#' \
       -e '/^TAU2_USER_SIM_LLM_ARGS=/d' .env   # per-run args (api_base .../v1/run/<id>) are set by demo_web.py

UI_PORT="$UI_PORT" SIM_HOST="$SIM_HOST" SIM_PORT="$SIM_PORT" LOGD="$LOGD" \
  .venv/bin/python "$HARNESS_DIR/scripts/demo_web.py" &
PID=$!
for _ in $(seq 20); do curl -sf -m 1 "http://localhost:$UI_PORT/api/tasks" >/dev/null && break; sleep 0.5; done
echo "[demo] http://localhost:$UI_PORT  (the agent for the selected task is prepared in advance). Ctrl+C here to stop."
[[ -z "${NO_BROWSER:-}" ]] && (cd /mnt/c && cmd.exe /c start "" "http://localhost:$UI_PORT" >/dev/null 2>&1 &)
wait "$PID"
