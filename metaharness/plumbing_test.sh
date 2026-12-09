#!/usr/bin/env bash
# Plumbing test of metaharness/ without a real proposer (stub/claude); the user simulator is the real Claude (Sonnet,
# a few dozen short calls). Run "plumb": base + 2 stub candidates, 2 train tasks x 1 rollout. Needs vLLM. ~10-20 min.
# Expect: 3 rows in evolution_summary.jsonl with PASS values, summary.json with trace paths, best.py, proxy errors=0.
set -uo pipefail
MH="$(cd "$(dirname "$0")" && pwd)"
. "$MH/../archive-slm/scripts/env.sh"
cd "$REPO_DIR" || exit 1
export CLAUDE_USER_BIN; CLAUDE_USER_BIN="$(command -v claude)" || { echo "claude CLI not found"; exit 1; }
STUB=$(mktemp -d); cp "$MH/stub/claude" "$STUB/claude"; chmod +x "$STUB/claude"
RUN=results/tau2_retail/local-agent_default/metaharness/plumb
rm -rf "$RUN" results/tau2_retail/local-agent_default/rollouts/mh_plumb_*
MH_STUB_DIR="$STUB" bash "$MH/run.sh" --run plumb --tasks 2 --k 1 --batch 2 --iterations 2 --quota_retries 0
grep -c "^stub claude args" "$RUN/stub_claude_calls.log" | sed "s/^/stub proposer calls: /"
echo "== evolution_summary"; cat "$RUN/evolution_summary.jsonl"
echo "== frontier"; cat "$RUN/frontier_val.json"
echo "== base summary (first task)"; .venv/bin/python -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['pass'], d['rollouts'], d['tasks'][0]['tau2_task_id'], d['tasks'][0]['rollouts'][0]['trace_md'])" "$RUN/evals/base/summary.json"
ls "$RUN" "$RUN/candidates"; [[ -f "$RUN/best.py" ]] && echo "best.py OK"
echo "== proxy"; .venv/bin/python -c "import json,sys; r=[json.loads(l) for l in open(sys.argv[1])]; print('calls', len(r), 'errors', sum(bool(x['err']) for x in r))" "$(ls -t "$MH"/logs/claude-user-calls-*.jsonl | head -1)"
