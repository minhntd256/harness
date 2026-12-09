"""Summarise eval_results.yaml of one rollout dir: per-task pass rate over rollouts + overall mean.

Usage: python3 21_summarize.py <rollout dir>   (workspaces are example{i}_rollout{j})
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

class _Loader(yaml.SafeLoader):
    pass


# eval_results.yaml carries python/object tags (tau2 RewardType keys): read them as plain strings.
_Loader.add_multi_constructor("tag:yaml.org,2002:python/",
                              lambda loader, suffix, node: str(suffix))

d = Path(sys.argv[1])
res = yaml.load((d / "eval_results.yaml").read_text(), Loader=_Loader)
rows = res if isinstance(res, list) else res.get("results", res)
per = defaultdict(list)
for r in rows:
    m = re.search(r"example(\d+)_rollout(\d+)", str(r.get("workspace_dir", "")))
    if m:
        per[int(m.group(1))].append(float(r.get("score") or 0.0))
allv = [v for vs in per.values() for v in vs]
# repo score = mean(DB, COMMUNICATE) (partial credit); τ² standard pass = both, i.e. score == 1.
n = max(len(allv), 1)
print(f"{d.name}: tasks={len(per)} rollouts={len(allv)} PASS={100 * sum(v >= 1 for v in allv) / n:.1f}%"
      f"  (repo partial-credit mean={100 * sum(allv) / n:.1f}%)")
print("per task (example: scores):", " ".join(f"{k}:{''.join('1' if v >= 1 else '0' for v in per[k])}"
                                            for k in sorted(per)))

# Optional data file (the one the run used): PASS and pass^k per split. example{i} = i-th entry of the file.
if len(sys.argv) > 2:
    import json
    data = json.loads(Path(sys.argv[2]).read_text())
    splits = defaultdict(list)
    for k in per:
        splits[data[k].get("split", "?") if k < len(data) else "?"].append(k)
    for name in sorted(splits) + ["all"]:
        ks = sorted(per) if name == "all" else splits[name]
        vs = [v for k in ks for v in per[k]]
        full = [k for k in ks if per[k] and all(v >= 1 for v in per[k])]
        print(f"  {name:>5}: tasks={len(ks)} rollouts={len(vs)} PASS={100 * sum(v >= 1 for v in vs) / max(len(vs), 1):.1f}%"
              f"  pass^k (all rollouts pass)={len(full)}/{len(ks)} = {100 * len(full) / max(len(ks), 1):.1f}%")
