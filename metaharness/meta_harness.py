"""Meta-Harness (arXiv 2603.28052) for the τ² retail harness, on top of the archive-slm pipeline.

Loop, after stanford-iris-lab/meta-harness reference_examples/*/meta_harness.py:
  iteration 0  evaluate the seed harness (the same one GEPA started from) on the SEARCH tasks
  iteration k  `claude -p` (Opus) runs in the run dir. It reads every earlier candidate's code, per-task scores
               and full traces, writes ONE new candidate (candidates/<name>.py) and pending_eval.json.
               The loop import-checks it, evaluates it on the SEARCH tasks, and appends evolution_summary.jsonl.
The search tasks are the first N_TASKS train tasks of data/tau2_retail.json, which are the same tasks GEPA used.
Test tasks are never evaluated here. The best candidate on search is copied to best.py; test it with
archive-slm/scripts/22_eval_claude_user.sh, as printed at the end.

Run from $REPO_DIR with its venv python (metaharness/run.sh does this). Resumable: rerun the same command.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = Path.cwd()
sys.path.insert(0, str(REPO))
from src.optimize import claude_cli  # noqa: E402  (patch 003: claude -p runner that waits out usage limits)

DOMAIN = "tau2_retail"
ROLL = REPO / f"results/{DOMAIN}/local-agent_default/rollouts"
GEPA_SEED = REPO / f"results/{DOMAIN}/local-agent_default/gepa/cu_v2_seed1/shared/config/seed_config.py"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: str(suffix))


def log(msg):
    print(f"[{datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


class Run:
    def __init__(self, a):
        self.a = a
        self.dir = REPO / f"results/{DOMAIN}/local-agent_default/metaharness/{a.run}"
        self.cand = self.dir / "candidates"
        self.evals = self.dir / "evals"
        self.summary = self.dir / "evolution_summary.jsonl"
        self.frontier = self.dir / "frontier_val.json"
        self.pending = self.dir / "pending_eval.json"
        self.data = REPO / f"data/{DOMAIN}_mh_{a.run}.json"
        self.config = REPO / f"tasks/{DOMAIN}/mh_{a.run}.yaml"

    # ── setup ────────────────────────────────────────────────
    def setup(self):
        for d in (self.cand, self.evals, self.dir / "proposer_logs"):
            d.mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / "SKILL.md", self.dir / "SKILL.md")
        if not (self.dir / "docs").exists():  # the same SDK docs the GEPA proposer had
            shutil.copytree(REPO / "docs", self.dir / "docs", ignore=shutil.ignore_patterns("dep"))
        base = self.cand / "base.py"
        if not base.exists():
            if GEPA_SEED.exists():
                shutil.copy(GEPA_SEED, base)
            else:  # same seed GEPA builds (src/gepa_optimize.py)
                from src.task_setups import get_seed_candidate
                from src.dataloader import prepare_task
                _, task_prompt, _ = prepare_task(task_id=DOMAIN, model_name="local-agent", rollout_version="gepa",
                                                 prompt_name="default", max_examples=1,
                                                 data_path=f"data/{DOMAIN}.json", task_dir=f"tasks/{DOMAIN}")
                base.write_text(get_seed_candidate(DOMAIN, task_prompt)["agent_code"])
        train = [e for e in json.loads((REPO / f"data/{DOMAIN}.json").read_text()) if e["split"] == "train"]
        search = train[: self.a.tasks]
        self.data.write_text(json.dumps(search, indent=1))
        cfg = yaml.safe_load((REPO / f"tasks/{DOMAIN}/run_test.yaml").read_text())
        cfg.update(data_path=str(self.data.relative_to(REPO)), max_examples=len(search),
                   n_responses=self.a.k, agent_batch_size=self.a.batch, rollout_version=f"mh_{self.a.run}")
        self.config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        self.ids = [e["task"]["id"] for e in search]
        log(f"run dir {self.dir}; search = first {len(search)} train tasks x {self.a.k} rollouts; "
            f"batch {self.a.batch}; max_time {cfg.get('max_time')}")

    # ── state ────────────────────────────────────────────────
    def rows(self):
        if not self.summary.exists():
            return []
        return [json.loads(l) for l in self.summary.read_text().splitlines() if l.strip()]

    def best(self):
        ok = [r for r in self.rows() if r.get("pass") is not None]
        return max(ok, key=lambda r: (r["pass"], -r["iteration"])) if ok else None

    def write_frontier(self):
        per = {}
        for r in self.rows():
            s = self.evals / r["name"] / "summary.json"
            if r.get("pass") is None or not s.exists():
                continue
            for t in json.loads(s.read_text())["tasks"]:
                p = t["passed"] / max(len(t["rollouts"]), 1)
                if p > per.get(t["tau2_task_id"], {}).get("pass", -1):
                    per[t["tau2_task_id"]] = {"best": r["name"], "pass": round(p, 3)}
        b = self.best()
        self.frontier.write_text(json.dumps({"best": b and {"name": b["name"], "pass": b["pass"]},
                                             "per_task_best": per}, indent=1))

    # ── evaluation ───────────────────────────────────────────
    def evaluate(self, name):
        rdir = ROLL / f"mh_{self.a.run}_{name}"
        flag = os.environ.get("CLAUDE_USER_QUOTA_FLAG")
        for attempt in range(self.a.quota_retries + 1):
            if not vllm_up():
                log("STOP: vLLM is not reachable")
                sys.exit(3)
            args = ["--config", str(self.config), "--model_name", "local-agent",
                    "--agent_file", str(self.cand / f"{name}.py")]
            with open(self.dir / "eval.log", "a") as lf:
                for mod in ("src.collect", "src.evaluate"):
                    lf.write(f"\n==== {datetime.now()} {mod} {name}\n"); lf.flush()
                    subprocess.run([sys.executable, "-W", "ignore", "-m", mod, *args], stdout=lf, stderr=lf)
            if flag and Path(flag).exists() and Path(flag).stat().st_size:
                log(f"Claude user-simulator usage limit hit while evaluating {name}: discarding its rollouts, "
                    f"waiting {self.a.quota_wait} min (attempt {attempt + 1})")
                shutil.rmtree(rdir, ignore_errors=True)
                Path(flag).write_text("")
                time.sleep(self.a.quota_wait * 60)
                continue
            return self.score(name, rdir)
        log(f"STOP: usage limit persisted for {self.a.quota_retries} retries")
        sys.exit(4)

    def score(self, name, rdir):
        res_file = rdir / "eval_results.yaml"
        if not res_file.exists():
            return None
        res = yaml.load(res_file.read_text(), Loader=_Loader)
        rows = res if isinstance(res, list) else res.get("results", res)
        per = {}
        for r in rows:
            m = re.search(r"example(\d+)_rollout(\d+)", str(r.get("workspace_dir", "")))
            if not m:
                continue
            i, j = int(m.group(1)), int(m.group(2))
            ws = rdir / f"example{i}_rollout{j}"
            traces = sorted(str(p) for p in (rdir / f"{ws.name}_logs").glob("trace_*.md"))
            per.setdefault(i, []).append({"rollout": j, "score": float(r.get("score") or 0.0),
                                          "feedback": r.get("feedback", ""), "trace_md": traces[0] if traces else None})
        tasks = [{"example": i, "tau2_task_id": self.ids[i] if i < len(self.ids) else None,
                  "passed": sum(x["score"] >= 1 for x in per[i]), "rollouts": sorted(per[i], key=lambda x: x["rollout"])}
                 for i in sorted(per)]
        n = sum(len(t["rollouts"]) for t in tasks)
        pas = sum(t["passed"] for t in tasks)
        out = {"name": name, "pass": round(100 * pas / max(n, 1), 1), "passed": pas, "rollouts": n, "tasks": tasks}
        (self.evals / name).mkdir(parents=True, exist_ok=True)
        (self.evals / name / "summary.json").write_text(json.dumps(out, indent=1))
        shutil.copy(self.cand / f"{name}.py", self.evals / name / f"{name}.py")
        return out

    def record(self, iteration, c, out, t_prop=None, t_eval=None):
        b = self.best()
        row = {"iteration": iteration, "name": c["name"], "parent": c.get("parent"),
               "hypothesis": c.get("hypothesis", ""), "changes": c.get("changes", ""),
               "pass": out and out["pass"], "passed": out and out["passed"], "rollouts": out and out["rollouts"],
               "delta_vs_best": round(out["pass"] - b["pass"], 1) if (out and b) else None,
               "status": c.get("status", "ok" if out else "eval_failed"),
               "timing_s": {"propose": t_prop and round(t_prop), "eval": t_eval and round(t_eval)}}
        with open(self.summary, "a") as f:
            f.write(json.dumps(row) + "\n")
        self.write_frontier()
        log(f"  {c['name']}: " + (f"PASS {out['pass']}% ({out['passed']}/{out['rollouts']})" if out else row["status"])
            + (f"  delta vs best {row['delta_vs_best']:+.1f}" if row["delta_vs_best"] is not None else ""))

    # ── proposer ─────────────────────────────────────────────
    def propose(self, iteration):
        self.pending.unlink(missing_ok=True)
        prompt = (f"Run iteration {iteration} of the Meta-Harness loop. Follow SKILL.md in this directory exactly.\n"
                  f"Run directory (your working directory): {self.dir}\n"
                  f"- evolution_summary.jsonl: every candidate so far and its search score\n"
                  f"- frontier_val.json: best candidate overall and per task\n"
                  f"- evals/<name>/summary.json: per-task scores, feedback and trace paths\n"
                  f"- candidates/<name>.py: candidate source\n"
                  f"Write exactly one new candidate to candidates/<new_name>.py and then write {self.pending}.")
        system = (self.dir / "SKILL.md").read_text()
        t0 = time.time()
        r = claude_cli.run(cwd=str(self.dir), message=prompt, system=system, model=self.a.model,
                           effort=self.a.effort, timeout=self.a.propose_timeout, log=log)
        (self.dir / "proposer_logs" / f"iter{iteration:02d}.json").write_text(json.dumps(r, indent=1))
        log(f"  proposer: {time.time() - t0:.0f}s, notional ${r['cost']:.2f}" + (f", error: {r['error']}" if r["error"] else ""))
        return time.time() - t0

    def pending_candidate(self):
        if not self.pending.exists():
            return None
        try:
            c = json.loads(self.pending.read_text())
            c = c["candidates"][0] if "candidates" in c else c
        except (json.JSONDecodeError, KeyError, IndexError):
            return {"name": "?", "status": "bad_pending_json"}
        name = str(c.get("name", ""))
        done = {r["name"] for r in self.rows()}
        if not NAME_RE.match(name) or name in done or not (self.cand / f"{name}.py").exists():
            c["status"] = "invalid_name_or_missing_file"
            return c
        chk = subprocess.run([sys.executable, "-c",
                              "import importlib.util,sys; s=importlib.util.spec_from_file_location('m',sys.argv[1]); "
                              "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                              "assert callable(m.build_agent); print('OK')", str(self.cand / f"{name}.py")],
                             capture_output=True, text=True, timeout=120)
        if "OK" not in chk.stdout:
            c["status"] = "import_failed: " + chk.stderr[-300:]
        return c


def vllm_up():
    env = dict(l.split("=", 1) for l in (REPO / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))
    url = env.get("VLLM_BASE_URL", "").strip()
    return subprocess.run(["curl", "-sf", "-m", "10", f"{url}/models"], capture_output=True).returncode == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="r1")
    p.add_argument("--iterations", type=int, default=20, help="total proposer iterations; a resumed run continues up to this")
    p.add_argument("--tasks", type=int, default=30, help="search set = first N train tasks")
    p.add_argument("--k", type=int, default=2, help="rollouts per search task")
    p.add_argument("--batch", type=int, default=6, help="parallel rollouts")
    p.add_argument("--model", default="opus")
    p.add_argument("--effort", default=os.environ.get("CLAUDE_PROPOSER_EFFORT", "medium"))
    p.add_argument("--propose_timeout", type=int, default=2400)
    p.add_argument("--quota_wait", type=int, default=30, help="minutes to wait after a user-simulator limit hit")
    p.add_argument("--quota_retries", type=int, default=12)
    a = p.parse_args()
    run = Run(a)
    run.setup()

    if not any(r["name"] == "base" for r in run.rows()):
        log("iteration 0: seed harness (base)")
        t0 = time.time()
        run.record(0, {"name": "base", "hypothesis": "seed harness"}, run.evaluate("base"), t_eval=time.time() - t0)

    start = max(r["iteration"] for r in run.rows()) + 1
    c = run.pending_candidate()  # resume: proposed but not yet evaluated
    if c and c.get("status") is None:
        log(f"resume: evaluating pending candidate {c['name']}")
        t0 = time.time()
        run.record(start, c, run.evaluate(c["name"]), t_eval=time.time() - t0)
        start += 1
    run.pending.unlink(missing_ok=True)

    for it in range(start, a.iterations + 1):
        b = run.best()
        log(f"iteration {it}: best so far {b['name']} {b['pass']}%")
        t_prop = run.propose(it)
        c = run.pending_candidate()
        if c is None:
            run.record(it, {"name": "-", "status": "no_candidate"}, None, t_prop)
            continue
        if c.get("status"):
            run.record(it, c, None, t_prop)
            continue
        log(f"  candidate {c['name']}: {str(c.get('hypothesis', ''))[:120]}")
        t0 = time.time()
        run.record(it, c, run.evaluate(c["name"]), t_prop, time.time() - t0)
        run.pending.unlink(missing_ok=True)

    b = run.best()
    shutil.copy(run.cand / f"{b['name']}.py", run.dir / "best.py")
    rel = (run.dir / "best.py").relative_to(REPO)
    log(f"done. best on search: {b['name']} {b['pass']}%  -> {rel}")
    log(f"test it (40 tasks x 3, Claude user): cd /mnt/d/Harness/archive-slm && "
        f"DOMAIN=retail bash scripts/22_eval_claude_user.sh \"mh_{a.run}_t900:{rel}\"")


if __name__ == "__main__":
    main()
