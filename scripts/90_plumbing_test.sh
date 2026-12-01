#!/usr/bin/env bash
# Plumbing test of GEPA + the claude-cli proposer WITHOUT real Claude: scripts/stub/claude stands in for it
# (appends a comment to project/agent.py, reports $5). Uses 4 known-hard test tasks so the proposer fires.
# Needs vLLM on. ~20-30 min. Expect in the tail: "Proposer workspace", no "validation failed", a [cost] line with proposer=$5+.
set -uo pipefail
. "$(dirname "$0")/env.sh"
STUB=$(mktemp -d); cp "$HARNESS_DIR/scripts/stub/claude" "$STUB/claude"; chmod +x "$STUB/claude"
export PATH="$STUB:$PATH"
cd "$REPO_DIR" || exit 1
.venv/bin/python - <<'PY'
import json
d = json.load(open("data/tau2_airline_test.json"))
json.dump([d[i] for i in (2, 4, 5, 7)], open("data/tau2_airline_stub.json", "w"), indent=1)
PY
sed 's#^data_path:.*#data_path: "data/tau2_airline_stub.json"#' tasks/tau2_airline/gepa_optimize.yaml > tasks/tau2_airline/gepa_stub.yaml
RUN=results/tau2_airline/local-agent_default/gepa/stubtest; rm -rf "$RUN"
.venv/bin/python -W ignore -m src.gepa_optimize --config tasks/tau2_airline/gepa_stub.yaml \
  --model_name local-agent --reflection_lm claude-cli-opus --max_examples 4 --train_ratio 0.5 \
  --max_cost 3 --no_improvement_patience 3 --run_dir "$RUN" > "$LOGD/plumbing-test.log" 2>&1
echo "rc=$?  (full log: $LOGD/plumbing-test.log)"
grep -iE "proposer|valid|cost\]|Iteration|Exception" "$RUN/gepa.log" | tail -15
