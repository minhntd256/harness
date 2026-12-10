#!/usr/bin/env bash
# Restore a run saved by save_state.sh into this machine's upstream clone, then resume it with run.sh.
# Usage (WSL): bash /mnt/d/Harness/metaharness/resume_state.sh [run]   (default r1)
set -euo pipefail
MH="$(cd "$(dirname "$0")" && pwd)"
. "$MH/../archive-slm/scripts/env.sh"
RUN="${1:-r1}"
SNAP="$MH/state/$RUN"
DST="$REPO_DIR/results/tau2_retail/local-agent_default/metaharness/$RUN"
ROLL="$REPO_DIR/results/tau2_retail/local-agent_default/rollouts"
[[ -f "$SNAP/run/evolution_summary.jsonl" ]] || { echo "STOP: no snapshot at $SNAP"; exit 1; }
[[ -d "$REPO_DIR/.venv" ]] || { echo "STOP: $REPO_DIR has no .venv; run archive-slm/setup.sh first"; exit 1; }
if [[ -e "$DST" ]]; then echo "STOP: $DST already exists; move it away first"; exit 1; fi

mkdir -p "$DST" "$ROLL"
cp -r "$SNAP/run/." "$DST/"
grep -rlF "@REPO@" "$DST" | xargs -r sed -i "s#@REPO@#$REPO_DIR#g"
tar -xzf "$SNAP/traces.tar.gz" -C "$ROLL"

n=$(wc -l < "$DST/evolution_summary.jsonl")
miss=$(grep -ho '"trace_md": "[^"]*"' "$DST"/evals/*/summary.json | cut -d'"' -f4 | while read -r f; do [[ -f "$f" ]] || echo x; done | wc -l)
echo "restored $RUN: $n iterations, $miss missing trace files"
echo "resume with: bash /mnt/d/Harness/metaharness/run.sh --run $RUN    (continues up to --iterations, default 20)"
