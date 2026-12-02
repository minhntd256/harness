"""OpenAI-compatible /v1/chat/completions proxy that answers with `claude -p` (Claude subscription).

Used as the τ² user simulator: tau2 calls litellm with model "openai/claude-user" and api_base pointing here.
Each request is one `claude -p` call with no tools, no session, no settings/MCP, run in an empty temp dir.
The tau2 system prompt becomes --system-prompt; the (role-flipped) history is rendered as a transcript.

Env: CLAUDE_USER_MODEL (default claude-sonnet-5-5), CLAUDE_USER_BIN (claude), CLAUDE_USER_EFFORT (low), CLAUDE_USER_CONCURRENCY (8),
     CLAUDE_USER_LOG (path of a JSONL call log), CLAUDE_USER_QUOTA_FLAG (file touched on a usage-limit error).
Usage: python claude_user_proxy.py <host> <port>
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.environ.get("CLAUDE_USER_MODEL", "claude-sonnet-5-5")
CLAUDE_BIN = os.environ.get("CLAUDE_USER_BIN", "claude")  # plumbing test: the real claude while a stub is on PATH
EFFORT = os.environ.get("CLAUDE_USER_EFFORT", "low")
SEM = threading.Semaphore(int(os.environ.get("CLAUDE_USER_CONCURRENCY", "8")))
LOG = os.environ.get("CLAUDE_USER_LOG")
QUOTA_FLAG = os.environ.get("CLAUDE_USER_QUOTA_FLAG")
QUOTA_RE = re.compile(r"hit your [\w\s-]*limit|usage limit|limit reached|rate.?limit", re.I)
_log_lock = threading.Lock()

SUFFIX = ("\n\n<output_format>\nYou are the CUSTOMER in the transcript below; AGENT is the customer-service agent. "
          "Reply with only the customer's next message: plain text, no speaker label, no commentary.\n"
          "</output_format>")


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def render(messages: list[dict]) -> tuple[str, str]:
    """tau2 flips roles for the user simulator: 'user' = agent turns, 'assistant' = customer turns."""
    system = "\n\n".join(text_of(m.get("content")) for m in messages if m.get("role") == "system")
    lines = []
    for m in messages:
        role, txt = m.get("role"), text_of(m.get("content")).strip()
        if role == "system" or not txt:
            continue
        lines.append(f"{'CUSTOMER' if role == 'assistant' else 'AGENT'}: {txt}")
    if lines:
        prompt = "Transcript so far:\n\n" + "\n\n".join(lines) + "\n\nWrite the CUSTOMER's next message."
    else:
        prompt = "The conversation has not started yet. Write the CUSTOMER's first message."
    return system + SUFFIX, prompt


def call_claude(system: str, prompt: str) -> tuple[str, str]:
    """Returns (text, error)."""
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, "system.txt")
        with open(sp, "w") as f:
            f.write(system)
        cmd = [CLAUDE_BIN, "-p", "--model", MODEL, "--effort", EFFORT, "--tools", "", "--no-session-persistence",
               "--strict-mcp-config", "--setting-sources", "", "--output-format", "json",
               "--system-prompt-file", sp]
        try:
            p = subprocess.run(cmd, input=prompt, cwd=d, capture_output=True, text=True, timeout=240)
        except subprocess.TimeoutExpired:
            return "", "timeout"
    try:
        payload = json.loads(p.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        payload = {}
    text = str(payload.get("result") or "")
    if payload.get("is_error") or payload.get("subtype") != "success" or not text.strip():
        return "", f"rc={p.returncode} {text[:200]} {(p.stderr or '')[-300:]}".strip()
    return text.strip(), ""


def log(rec: dict) -> None:
    if LOG:
        with _log_lock, open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "claude-user", "object": "model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        system, prompt = render(req.get("messages", []))
        t0 = time.time()
        with SEM:
            text, err = call_claude(system, prompt)
            if err and not QUOTA_RE.search(err):  # one retry on transient errors
                text, err = call_claude(system, prompt)
        dt = round(time.time() - t0, 1)
        log({"t": time.strftime("%m-%d %T"), "sec": dt, "turns": len(req.get("messages", [])), "err": err[:300]})
        if err:
            if QUOTA_FLAG and QUOTA_RE.search(err):
                open(QUOTA_FLAG, "a").write(time.strftime("%m-%d %T ") + err[:300] + "\n")
            return self._send(503, {"error": {"message": f"claude -p failed: {err}", "type": "server_error"}})
        self._send(200, {
            "id": f"chatcmpl-{int(t0 * 1000)}", "object": "chat.completion", "created": int(t0),
            "model": req.get("model", "claude-user"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        })


if __name__ == "__main__":
    host, port = sys.argv[1], int(sys.argv[2])
    print(f"claude user proxy on http://{host}:{port}/v1 model={MODEL} effort={EFFORT}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
