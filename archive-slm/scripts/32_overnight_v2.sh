#!/usr/bin/env bash
# Overnight chain (run it yourself, it launches claude):  bash scripts/32_overnight_v2.sh
#  1. wait for a running plumbing test (90_plumbing_test.sh), if any
#  2. check that patch 006 works (stub proposal memory has a subsample score); warn and continue if not
#  3. GEPA optimisation, profile v2
#  4. evaluate on the 20 test tasks × 3 (max_time 900): base, v2 best, seed1 best
set -uo pipefail
. "$(dirname "$0")/env.sh"
S="$HARNESS_DIR/scripts"; LOG="$LOGD/overnight-$(date +%Y%m%d-%H%M%S).log"
say() { echo "[$(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
G=results/tau2_airline/local-agent_default/gepa
cd "$REPO_DIR" || exit 1

say "1. waiting for the plumbing test to finish"
while pgrep -f "gepa_stub.yaml" >/dev/null; do sleep 30; done
say "2. checking patch 006 in the plumbing-test memory"
if ! .venv/bin/python - "$G/stubtest/shared/proposal_memory/memory.json" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
recs = [r for r in json.load(open(sys.argv[1])) if r.get("iteration", 0) > 0]
ok = any(r.get("subsample_score_sum") is not None for r in recs)
print(f"   proposals={len(recs)} with subsample score={sum(r.get('subsample_score_sum') is not None for r in recs)}")
sys.exit(0 if ok else 1)
PY
then say "WARNING: patch 006 did not record scores (see logs/plumbing-test.log). Continuing anyway: it only"
     say "         affects the proposer memory, not GEPA selection (v2 still gets val x2 and max_time 900)."; fi

say "3. optimisation v2"
bash "$S/30_optimize.sh" v2 >> "$LOG" 2>&1
V2="$G/v2_seed1/shared/config/best_config.py"
[[ -f "$V2" ]] || { say "STOP: no $V2 after optimisation"; exit 1; }
mkdir -p "$G/v2_seed1/eval"; cp "$V2" "$G/v2_seed1/eval/v2best.py"
mkdir -p "$G/seed1/eval";    cp "$G/seed1/shared/config/best_config.py" "$G/seed1/eval/seed1best.py"

say "4. test evals (20 tasks x 3, max_time 900)"
bash "$S/20_eval_harness.sh" base900 "" 3                          2>&1 | tail -2 | tee -a "$LOG"
bash "$S/20_eval_harness.sh" t900 "$G/v2_seed1/eval/v2best.py" 3   2>&1 | tail -2 | tee -a "$LOG"
bash "$S/20_eval_harness.sh" t900 "$G/seed1/eval/seed1best.py" 3   2>&1 | tail -2 | tee -a "$LOG"
say "all done. Summary lines above; log: $LOG"
