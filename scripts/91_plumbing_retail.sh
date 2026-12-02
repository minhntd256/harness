#!/usr/bin/env bash
# Plumbing test of the retail profile (GEPA + Claude user simulator) WITHOUT a real Claude proposer:
# scripts/stub/claude stands in for the proposer, while the user-simulator proxy uses the real `claude` (Sonnet, a few
# dozen short calls). 4 retail train tasks (2 reflection, 2 val), budget $3 of stub proposals. Needs vLLM on. ~20-30 min.
# Expect: phases seed/reflection/candidate, proposer memory with subsample scores, proxy calls with no errors.
set -uo pipefail
. "$(dirname "$0")/env.sh"
cd "$REPO_DIR" || exit 1
export CLAUDE_USER_BIN; CLAUDE_USER_BIN="$(command -v claude)" || { echo "claude CLI not found"; exit 1; }
. "$HARNESS_DIR/scripts/lib_claude_user.sh"
claude_user_on || exit 1
STUB=$(mktemp -d); cp "$HARNESS_DIR/scripts/stub/claude" "$STUB/claude"; chmod +x "$STUB/claude"
export PATH="$STUB:$PATH"
.venv/bin/python - <<'PY'
import json
d = [e for e in json.load(open("data/tau2_retail.json")) if e["split"] == "train"]
json.dump(d[:4], open("data/tau2_retail_stub.json", "w"), indent=1)
PY
sed 's#^data_path:.*#data_path: "data/tau2_retail_stub.json"#' tasks/tau2_retail/gepa_optimize.yaml > tasks/tau2_retail/gepa_stub.yaml
RUN=results/tau2_retail/local-agent_default/gepa/stubtest; rm -rf "$RUN"
.venv/bin/python -W ignore -m src.gepa_optimize --config tasks/tau2_retail/gepa_stub.yaml \
  --model_name local-agent --reflection_lm claude-cli-opus --max_examples 4 --train_ratio 0.5 \
  --max_cost 3 --no_improvement_patience 3 --max_time 900 --agent_batch_size 6 --run_dir "$RUN" > "$LOGD/plumbing-retail.log" 2>&1
echo "rc=$?  (full log: $LOGD/plumbing-retail.log)"
grep -iE "proposer|valid|cost\]|Iteration|Exception" "$RUN/gepa.log" | tail -12
echo "== phases seen"
grep -oE "\[iter [0-9]+, (seed|reflection|candidate|valset)\]" "$RUN/gepa.log" | awk '{print $3}' | sort | uniq -c
echo "== proposer memory"
.venv/bin/python - "$RUN/shared/proposal_memory/memory.json" <<'PY'
import json, sys
for r in json.load(open(sys.argv[1])):
    print(r.get("iteration"), r.get("status"), r.get("subsample_score_sum"), r.get("val_score"))
PY
echo "== user-simulator proxy"
.venv/bin/python - "$CLAUDE_USER_LOG" <<'PY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1])]
print(f"calls={len(recs)} errors={sum(bool(r['err']) for r in recs)}")
PY
