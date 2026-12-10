#!/usr/bin/env bash
# Pack a Meta-Harness run's state into metaharness/state/<run>/ so it can be committed and resumed elsewhere
# with resume_state.sh. Keeps everything the loop and the proposer read: candidates, per-candidate summaries,
# evolution_summary, frontier, proposer logs, and the raw trace .md files of every evaluated candidate.
# Skips eval.log (hundreds of MB) and the per-rollout DB copies. Absolute repo paths become @REPO@.
# Usage (WSL): bash /mnt/d/Harness/metaharness/save_state.sh [run]   (default r1). Safe while the run is going.
set -euo pipefail
MH="$(cd "$(dirname "$0")" && pwd)"
. "$MH/../archive-slm/scripts/env.sh"
RUN="${1:-r1}"
SRC="$REPO_DIR/results/tau2_retail/local-agent_default/metaharness/$RUN"
ROLL="$REPO_DIR/results/tau2_retail/local-agent_default/rollouts"
DST="$MH/state/$RUN"
[[ -f "$SRC/evolution_summary.jsonl" ]] || { echo "STOP: no run at $SRC"; exit 1; }

rm -rf "$DST"; mkdir -p "$DST/run"
(cd "$SRC" && tar --exclude=eval.log --exclude=__pycache__ --exclude=best.py -cf - .) | tar -xf - -C "$DST/run"
grep -rlF "$REPO_DIR" "$DST/run" | xargs -r sed -i "s#$REPO_DIR#@REPO@#g"

# traces of evaluated candidates only (a candidate being evaluated right now is re-run on resume)
names=$(cd "$SRC/evals" && ls)
dirs=(); for n in $names; do [[ -d "$ROLL/mh_${RUN}_$n" ]] && dirs+=("mh_${RUN}_$n"); done
(cd "$ROLL" && find "${dirs[@]}" \( -path '*_logs/trace_*.md' -o -name eval_results.yaml \) -print0 \
  | tar --null -czf "$DST/traces.tar.gz" -T -)

host=$(sed -n 's/^VLLM_BASE_URL=//p' "$HARNESS_DIR/config.env" "$MH/../config.env" 2>/dev/null | head -1 | sed 's#https\?://##; s#[:/.].*##')
key=$(sed -n 's/^VLLM_API_KEY=//p' "$HARNESS_DIR/config.env" "$MH/../config.env" 2>/dev/null | head -1)
for s in $host $key; do
  [[ ${#s} -ge 6 ]] || continue
  if grep -rqiF "$s" "$DST/run" || zcat "$DST/traces.tar.gz" | grep -qiaF "$s"; then
    echo "STOP: the vLLM host or API key from config.env appears in the snapshot"; rm -rf "$DST"; exit 1
  fi
done
python3 - "$DST/run/evolution_summary.jsonl" <<'P'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
best = max((r for r in rows if r.get("pass") is not None), key=lambda r: r["pass"])
print(f"saved {len(rows)} iterations (last {rows[-1]['iteration']}), best {best['name']} {best['pass']}%")
P
du -sh "$DST"; echo "now: cd /mnt/d/Harness && git add metaharness/state && git commit -m 'Meta-Harness $RUN state' && git push"
