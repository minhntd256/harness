"""Interactive demo: a human plays the τ² retail customer and chats with the local agent through a web page.

It runs the same pipeline as the test evals (src.collect + src.evaluate, one task, one rollout); only the user
simulator is replaced. Two HTTP servers:
  * UI on UI_HOST:UI_PORT (default 127.0.0.1:8080): the page and /api/{tasks,state,warm,start,reply,suggest}.
  * User-simulator endpoint on SIM_HOST:SIM_PORT (default 172.17.0.1:8787), OpenAI-compatible /v1/chat/completions.
    tau2's UserSimulator (inside the task's MCP server) calls it via litellm (.env points TAU2_USER_SIM_* here, set
    by scripts/40_demo_web.sh). Each call shows the agent's message on the page and blocks until the human replies.

Pre-warming: the page asks for a "warm" run of the selected task + harness. Its container starts and the agent
reaches the greeting; that first customer request is held, so Start is instant. The OpenHands MCP tool timeout is
300 s, so a held request is released (###STOP###) after WARM_HOLD seconds and a fresh warm run started, while the
page is open (polled in the last IDLE_STOP seconds). A human reply is due within REPLY_SECONDS of the agent's message.
Each human turn also gets a suggested reply from Claude (same prompt as the Claude user simulator).

Run it through scripts/40_demo_web.sh (swaps .env and restores it on exit). Must run from the upstream repo dir.
"""
import itertools
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claude_user_proxy as cup  # noqa: E402  (render + call_claude: the same Claude customer as the test runs)

REPO = Path.cwd()
HERE = Path(__file__).resolve().parent
UI_HOST, UI_PORT = os.environ.get("UI_HOST", "127.0.0.1"), int(os.environ.get("UI_PORT", "8080"))
SIM_HOST, SIM_PORT = os.environ.get("SIM_HOST", "172.17.0.1"), int(os.environ.get("SIM_PORT", "8787"))
DEMO_DIR = Path(os.environ.get("DEMO_DIR", str(Path.home() / "harness-work" / "demo")))
LOGD = Path(os.environ.get("LOGD", str(HERE.parent / "logs")))
REPLY_SECONDS = int(os.environ.get("REPLY_SECONDS", "270"))   # < 300 s MCP tool timeout
WARM_HOLD = int(os.environ.get("WARM_HOLD", "150"))           # hold a warm greeting this long, then recycle
IDLE_STOP = int(os.environ.get("IDLE_STOP", "300"))           # stop warming if the page has not polled for this long
MAX_TIME = int(os.environ.get("DEMO_MAX_TIME", "3600"))
STOP = "###STOP###"
ROLLOUTS = REPO / "results/tau2_retail/local-agent_default/rollouts"
HARNESSES = {
    "base": None,
    "optimised": "results/tau2_retail/local-agent_default/gepa/cu_v2_seed1/eval/retailbest.py",
}


class _LenientLoader(yaml.SafeLoader):
    """eval_results.yaml holds python/object tags (tau2 enums); read them as None instead of executing anything."""


_LenientLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)

TASKS = json.load(open(REPO / "data" / "tau2_retail_test.json"))
TASK_BY_ID = {t["task"]["id"]: t for t in TASKS}


def task_summary(t: dict) -> dict:
    task = t["task"]
    ins = (task.get("user_scenario") or {}).get("instructions") or {}
    crit = task.get("evaluation_criteria") or {}
    return {
        "id": task["id"],
        "reason_for_call": ins.get("reason_for_call") or "",
        "known_info": ins.get("known_info") or "",
        "unknown_info": ins.get("unknown_info") or "",
        "task_instructions": "" if (ins.get("task_instructions") or "").strip() in ("", ".") else ins["task_instructions"],
        "gold_actions": [f"{a['name']}({json.dumps(a.get('arguments', {}), ensure_ascii=False)})" for a in crit.get("actions") or []],
        "communicate_info": crit.get("communicate_info") or [],
    }


LOCK = threading.Lock()
_ids = itertools.count(1)
CHILDREN: set = set()   # live src.collect / src.evaluate processes, stopped on exit
RUNS: dict = {}   # every run by id; its MCP server calls /v1/run/<id>/chat/completions


class Run:
    """One src.collect run of one task with one harness."""

    def __init__(self, task_id: str, harness: str, claimed: bool):
        self.id = next(_ids)
        self.task_id, self.harness, self.claimed = task_id, harness, claimed
        self.discarded = False
        self.phase = "starting"       # starting | human | agent | scoring | done | error | cancelled
        self.first_pending = True     # still waiting for the first user-sim request (the greeting)
        self.rv = None
        self.pending_agent = None     # agent message waiting for the human
        self.pending_reply = None     # last (agent, customer) pair not yet in trajectory.json
        self.traj_len_at_reply = 0
        self.deadline = 0.0
        self.reply_event = threading.Event()
        self.reply_text = None
        self.claim_event = threading.Event()
        if claimed:
            self.claim_event.set()
        self.sim_messages = None
        self.auto_end = False         # the human sent the closing line: end on the agent's next message
        self.suggestion, self.suggest_state, self.suggest_seq = None, None, 0
        self.result = self.error = None
        self.started_at = time.time()
        self.claimed_at = time.time() if claimed else None

    def sim_args(self) -> str:
        """Per-run TAU2_USER_SIM_LLM_ARGS: the run id is in the api_base, so requests are routed exactly."""
        return json.dumps({"api_base": f"http://{SIM_HOST}:{SIM_PORT}/v1/run/{self.id}", "api_key": "none",
                           "timeout": REPLY_SECONDS + 20, "num_retries": 0})

    def traj_path(self) -> Path | None:
        return ROLLOUTS / self.rv / "example0_rollout0/.tau2_retail/trajectory.json" if self.rv else None

    def busy(self) -> bool:
        return self.phase in ("starting", "human", "agent", "scoring")


class State:
    active: Run | None = None     # the run shown on the page
    warm: Run | None = None       # a prepared, unclaimed run
    last_poll = 0.0


ST = State()


def read_trajectory(run: Run) -> list[dict]:
    p = run.traj_path()
    if not p or not p.exists():
        return []
    try:
        raw = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    out = []
    for e in raw:
        kind, d = e.get("kind"), e.get("data", {})
        if kind == "assistant":
            if d.get("content"):
                out.append({"type": "agent", "text": d["content"]})
            for c in d.get("tool_calls") or []:
                out.append({"type": "call", "name": c.get("name"), "args": c.get("arguments")})
        elif kind == "user":
            out.append({"type": "customer", "text": d.get("content") or ""})
        elif kind == "tool":
            out.append({"type": "result", "error": bool(d.get("error")), "text": str(d.get("content") or "")[:600]})
    return out


def run_child(cmd: list[str], log, env: dict) -> int:
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=log, env=env)
    with LOCK:
        CHILDREN.add(proc)
    try:
        return proc.wait()
    finally:
        with LOCK:
            CHILDREN.discard(proc)


def stop_children(*_):
    """On Ctrl+C / SIGTERM: interrupt running collects (they clean up their containers), then exit."""
    with LOCK:
        procs = list(CHILDREN)
        for r in RUNS.values():
            discard(r)
    for p in procs:
        p.send_signal(signal.SIGINT)
    deadline = time.time() + 25
    for p in procs:
        try:
            p.wait(max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            p.kill()
    os._exit(0)


def run_pipeline(run: Run):
    stamp = time.strftime("%Y%m%d-%H%M%S") + f"-r{run.id}"
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    data_path = DEMO_DIR / f"task_{run.task_id}_{stamp}.json"
    data_path.write_text(json.dumps([TASK_BY_ID[run.task_id]]))
    cfg = yaml.safe_load(open(REPO / "tasks/tau2_retail/run_test.yaml"))
    ver = f"demo_{stamp}"
    cfg.update({"data_path": str(data_path), "max_examples": 1, "n_responses": 1, "agent_batch_size": 1,
                "eval_batch_size": 1, "resume": False, "max_time": MAX_TIME, "rollout_version": ver})
    cfg_path = DEMO_DIR / f"run_demo_{stamp}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    agent = HARNESSES[run.harness]
    args = ["--config", str(cfg_path), "--model_name", "local-agent", "--rollout_version", ver, "--n_responses", "1"]
    if agent:
        args += ["--agent_file", agent]
    with LOCK:
        run.rv = ver + (f"_{Path(agent).stem}" if agent else "")
    log_path = LOGD / f"demo-{stamp}.log"
    py = str(REPO / ".venv/bin/python")
    if os.environ.get("DEMO_DRY"):  # UI/endpoint self-test without vLLM or docker
        time.sleep(float(os.environ["DEMO_DRY"]))
        return
    env = dict(os.environ, TAU2_USER_SIM_LLM_ARGS=run.sim_args())  # .env must not set this key (40_demo_web.sh removes it)
    with open(log_path, "a") as log:
        log.write(f"task={run.task_id} harness={run.harness} rv={run.rv}\n")
        log.flush()
        rc = run_child([py, "-W", "ignore", "-m", "src.collect", *args], log, env)
        log.write(f"collect rc={rc}\n")
        with LOCK:
            run.pending_agent = None
            run.reply_event.set()
            if run.discarded or not run.claimed:
                run.phase = "cancelled" if run.claimed else "done"
                run.discarded = True
                return
            run.phase = "scoring"
        log.flush()
        rc2 = run_child([py, "-W", "ignore", "-m", "src.evaluate", *args], log, env)
        log.write(f"evaluate rc={rc2}\n")
    with LOCK:
        try:
            row = (yaml.load(open(ROLLOUTS / run.rv / "eval_results.yaml"), Loader=_LenientLoader) or [])[0]
            run.result = {"score": row.get("score"), "feedback": row.get("feedback")}
            run.phase = "done"
        except Exception as e:  # noqa: BLE001
            run.error = f"no eval result ({e}); collect rc={rc}, evaluate rc={rc2}; see {log_path}"
            run.phase = "error"


def launch(task_id: str, harness: str, claimed: bool) -> Run:
    run = Run(task_id, harness, claimed)
    RUNS[run.id] = run
    threading.Thread(target=run_pipeline, args=(run,), daemon=True).start()
    return run


def discard(run: Run | None):
    """Caller holds LOCK. A discarded run answers its held/next customer request with ###STOP### and is not scored."""
    if run:
        run.discarded = True
        run.claim_event.set()
        run.reply_event.set()


def ensure_warm(task_id: str, harness: str):
    """Caller holds LOCK. Keep exactly one warm run for (task, harness), unless a claimed run is still starting."""
    w = ST.warm
    if w and not w.discarded and w.task_id == task_id and w.harness == harness:
        return
    discard(w)
    ST.warm = None
    a = ST.active
    if a and a.busy() and a.first_pending:   # avoid two runs waiting for a greeting at once
        return
    ST.warm = launch(task_id, harness, claimed=False)


# ---------------- suggestions ----------------

def start_suggestion(run: Run):
    with LOCK:
        if run.phase != "human" or not run.sim_messages:
            return
        run.suggest_seq += 1
        seq, msgs = run.suggest_seq, list(run.sim_messages)
        run.suggestion, run.suggest_state = None, "working"

    def work():
        system, prompt = cup.render(msgs)
        text, err = cup.call_claude(system, prompt)
        with LOCK:
            if seq != run.suggest_seq:
                return
            if err or not text:
                run.suggest_state, run.suggestion = "error", (err or "empty")[:200]
            else:
                run.suggest_state, run.suggestion = "ready", text

    threading.Thread(target=work, daemon=True).start()


# ---------------- user-simulator endpoint (called by tau2 inside the task container) ----------------

def last_agent_text(messages: list[dict]) -> str:
    """tau2 flips roles for the user simulator: role 'user' = agent turns."""
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
            return (c or "").strip()
    return ""


def handle_customer_request(run_id, messages: list[dict]) -> str:
    agent_text = last_agent_text(messages)
    arrival = time.time()
    with LOCK:
        run = RUNS.get(run_id)
        if run is None or run.discarded or not run.busy():
            return STOP
        run.first_pending = False
        run.sim_messages = messages
        run.pending_agent = agent_text
    # A warm run waits here until Start claims it (or it is recycled).
    if not run.claim_event.wait(WARM_HOLD):
        with LOCK:
            discard(run)
            if ST.warm is run:
                ST.warm = None
                if time.time() - ST.last_poll < IDLE_STOP:
                    ST.warm = launch(run.task_id, run.harness, claimed=False)
        return STOP
    with LOCK:
        if run.discarded:
            return STOP
        if run.auto_end:              # agent answered the customer's goodbye: end like the τ² user simulator does
            run.phase = "agent"
            run.pending_reply = {"agent": agent_text, "customer": STOP}
            run.traj_len_at_reply = len(read_trajectory(run))
            run.pending_agent = None
            return STOP
        run.reply_event = threading.Event()
        run.reply_text = None
        run.pending_reply = None
        run.deadline = arrival + REPLY_SECONDS
        run.phase = "human"
        ev = run.reply_event
    start_suggestion(run)
    ev.wait(max(1.0, run.deadline - time.time()))
    with LOCK:
        text = run.reply_text if (run.reply_text and not run.discarded) else STOP
        if run.phase == "human":
            run.phase = "agent"
        run.pending_reply = {"agent": agent_text, "customer": text}
        run.traj_len_at_reply = len(read_trajectory(run))
        run.pending_agent = None
    return text


class SimHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass   # the client closed or reloaded mid-request: harmless

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "human-user", "object": "model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        parts = self.path.strip("/").split("/")          # v1/run/<id>/chat/completions
        run_id = int(parts[2]) if len(parts) >= 3 and parts[1] == "run" and parts[2].isdigit() else None
        text = handle_customer_request(run_id, req.get("messages", []))
        t0 = time.time()
        self._send(200, {
            "id": f"chatcmpl-{int(t0 * 1000)}", "object": "chat.completion", "created": int(t0),
            "model": req.get("model", "human-user"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })


# ---------------- UI ----------------

def state_json() -> dict:
    """Caller holds LOCK."""
    w = ST.warm
    warm = None
    if w and not w.discarded:
        warm = {"task_id": w.task_id, "harness": w.harness,
                "ready": not w.first_pending, "elapsed": int(time.time() - w.started_at)}
    a = ST.active
    if not a:
        return {"phase": "idle", "warm": warm}
    transcript = read_trajectory(a)
    if a.pending_reply and len(transcript) <= a.traj_len_at_reply:
        transcript += [{"type": "agent", "text": a.pending_reply["agent"]},
                       {"type": "customer", "text": a.pending_reply["customer"]}]
    if a.phase == "human" and a.pending_agent is not None:
        transcript.append({"type": "agent", "text": a.pending_agent, "pending": True})
    human = a.phase == "human"
    return {
        "phase": a.phase, "task_id": a.task_id, "harness": a.harness, "warm": warm,
        "seconds_left": max(0, int(a.deadline - time.time())) if human else None,
        "transcript": transcript, "result": a.result, "error": a.error,
        "elapsed": int(time.time() - (a.claimed_at or a.started_at)),
        "suggestion": a.suggestion if human else None, "suggest_state": a.suggest_state if human else None,
        "suggest_seq": a.suggest_seq,
    }


class UIHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass   # the client closed or reloaded mid-request: harmless

    def _body(self):
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (HERE / "demo_web.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/tasks":
            return self._send(200, [task_summary(t) for t in TASKS])
        if self.path == "/api/state":
            with LOCK:
                ST.last_poll = time.time()
                st = state_json()
            return self._send(200, st)   # send outside the lock: a slow client (ngrok) must not stall the runs
        self._send(404, {"error": "not found"})

    def do_POST(self):
        b = self._body()
        if self.path in ("/api/warm", "/api/start"):
            tid, harness = str(b.get("task_id")), b.get("harness")
            if tid not in TASK_BY_ID or harness not in HARNESSES:
                return self._send(400, {"error": "bad task or harness"})
            with LOCK:
                ST.last_poll = time.time()
                if ST.active and ST.active.busy():
                    if self.path == "/api/start":
                        return self._send(409, {"error": "a conversation is already running"})
                    return self._send(200, {"ok": True, "note": "busy"})
                if self.path == "/api/warm":
                    ensure_warm(tid, harness)
                    return self._send(200, {"ok": True})
                w = ST.warm
                if w and not w.discarded and w.task_id == tid and w.harness == harness:
                    ST.active, ST.warm = w, None
                    w.claimed, w.claimed_at = True, time.time()
                    w.claim_event.set()
                else:
                    discard(w)
                    ST.warm = None
                    ST.active = launch(tid, harness, claimed=True)
            return self._send(200, {"ok": True})
        if self.path == "/api/cancel":
            with LOCK:
                a = ST.active
                if not a or a.phase not in ("starting", "human", "agent"):
                    return self._send(409, {"error": "nothing to cancel"})
                discard(a)
                a.phase, a.pending_agent = "cancelled", None
            return self._send(200, {"ok": True})
        if self.path == "/api/suggest":
            with LOCK:
                a = ST.active
            if a:
                start_suggestion(a)
            return self._send(200, {"ok": True})
        if self.path == "/api/reply":
            text = str(b.get("text") or "").strip()
            with LOCK:
                a = ST.active
                if not a or a.phase != "human":
                    return self._send(409, {"error": "not your turn"})
                if not text:
                    return self._send(400, {"error": "empty"})
                a.reply_text = text
                a.auto_end = bool(b.get("closing"))
                a.reply_event.set()
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})


def serve(host, port, handler, name):
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    print(f"{name} on http://{host}:{port}", flush=True)
    srv.serve_forever()


def strip_global_sim_args():
    """src.utils does load_dotenv(override=True): a TAU2_USER_SIM_LLM_ARGS line in .env would override the per-run
    value. Only touch the demo's temporary .env (user simulator = human-user, written by 40_demo_web.sh, which restores
    the original .env on exit)."""
    p = REPO / ".env"
    lines = p.read_text().splitlines(keepends=True)
    if not any(l.startswith("TAU2_USER_SIM_MODEL=openai/human-user") for l in lines):
        sys.exit(".env user simulator is not openai/human-user: start the demo with scripts/40_demo_web.sh")
    kept = [l for l in lines if not l.startswith("TAU2_USER_SIM_LLM_ARGS=")]
    if len(kept) != len(lines):
        p.write_text("".join(kept))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_children)
    signal.signal(signal.SIGINT, stop_children)
    if not os.environ.get("DEMO_DRY"):
        strip_global_sim_args()
    threading.Thread(target=serve, args=(SIM_HOST, SIM_PORT, SimHandler, "user-sim endpoint"), daemon=True).start()
    serve(UI_HOST, UI_PORT, UIHandler, "demo UI")
