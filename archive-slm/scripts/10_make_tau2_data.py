"""Build data/tau2_<domain>.json for slm-harness-adaptation from a tau2-bench checkout.

The repo ships tasks/tau2_airline but not its data file. Each example is
{"id", "split", "prompt", "task"}, where "task" is the raw tau2 task dict that
src/task_setups/tau2_airline.py writes to the workspace. Train-split tasks come
first, because GEPA optimises on the first `max_examples` examples (train/val via
train_ratio), so test tasks never take part in optimisation.

Usage: python 10_make_tau2_data.py <tau2-bench dir> <out json> [domain=airline]
"""
import json
import sys
from pathlib import Path

PROMPT = ("A customer is waiting. Call `start_conversation` to receive their opening request, "
          "then help them according to the policy.")


def main() -> None:
    tau2 = Path(sys.argv[1])
    out = Path(sys.argv[2])
    domain = sys.argv[3] if len(sys.argv) > 3 else "airline"
    ddir = tau2 / "data" / "tau2" / "domains" / domain
    tasks = {str(t["id"]): t for t in json.loads((ddir / "tasks.json").read_text())}
    split = json.loads((ddir / "split_tasks.json").read_text())
    data = []
    for name in ("train", "test"):
        for tid in split[name]:
            data.append({"id": f"tau2_{domain}_{tid}", "split": name, "prompt": PROMPT,
                         "task": tasks[str(tid)]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    n = {k: sum(e["split"] == k for e in data) for k in ("train", "test")}
    print(f"{out}: {len(data)} examples, train={n['train']} (indices 0..{n['train'] - 1}), "
          f"test={n['test']} (indices {n['train']}..{len(data) - 1})")


if __name__ == "__main__":
    main()
