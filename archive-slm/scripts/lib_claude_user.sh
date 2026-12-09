# Sourced (not run): make CLAUDE the τ² user simulator for the rest of the calling script.
# Call claude_user_on from inside $REPO_DIR after env.sh. It starts scripts/claude_user_proxy.py on the docker bridge,
# points .env's user simulator at it, and installs an EXIT trap that restores .env and stops the proxy.
# Env: CLAUDE_USER_MODEL (claude-sonnet-5-5), CLAUDE_USER_PORT (8787).
claude_user_on() {
  local host=172.17.0.1 port="${CLAUDE_USER_PORT:-8787}" stamp; stamp=$(date +%Y%m%d-%H%M%S)
  export CLAUDE_USER_LOG="$LOGD/claude-user-calls-$stamp.jsonl" CLAUDE_USER_QUOTA_FLAG="$LOGD/claude-user-quota-$stamp.txt"
  grep -q "^TAU2_USER_SIM_MODEL=openai/local-agent" .env || {
    echo ".env user simulator is not local-agent (left over from a crash? restore .env.vllm-user)"; return 1; }
  cp .env .env.vllm-user
  .venv/bin/python "$HARNESS_DIR/scripts/claude_user_proxy.py" "$host" "$port" >> "$LOGD/claude-user-proxy-$stamp.log" 2>&1 &
  CLAUDE_USER_PROXY_PID=$!
  trap 'kill "$CLAUDE_USER_PROXY_PID" 2>/dev/null; mv -f .env.vllm-user .env; echo "[claude-user] restored .env, stopped proxy"' EXIT
  trap 'exit 130' INT TERM
  local i; for i in $(seq 30); do curl -sf -m 2 "http://$host:$port/v1/models" >/dev/null && break; sleep 1; done
  curl -sf -m 2 "http://$host:$port/v1/models" >/dev/null || { echo "claude user proxy did not start"; return 1; }
  sed -i -e 's#^TAU2_USER_SIM_MODEL=.*#TAU2_USER_SIM_MODEL=openai/claude-user#' \
         -e "s#^TAU2_USER_SIM_LLM_ARGS=.*#TAU2_USER_SIM_LLM_ARGS='{\"api_base\": \"http://$host:$port/v1\", \"api_key\": \"none\", \"timeout\": 600, \"num_retries\": 1}'#" .env
  echo "[claude-user] user simulator = ${CLAUDE_USER_MODEL:-claude-sonnet-5-5} via http://$host:$port/v1; calls log $CLAUDE_USER_LOG"
}
