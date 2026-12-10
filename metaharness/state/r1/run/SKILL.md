# Meta-Harness: τ² retail customer-service agent

Run ONE iteration of harness evolution. **You do not run benchmarks.** You analyse earlier candidates' code, scores
and traces, then write one new candidate harness. The outer loop (`meta_harness.py`) evaluates it.

## The setting
- **Executor (fixed, cannot change):** Qwen3-32B-AWQ, a 4-bit 32B model on vLLM with 64k context. It is a small
  model: it often ignores prose instructions, skips confirmation, mixes up orders and item variants, does mental
  arithmetic wrong, and ends conversations early. Mechanisms enforced in code work better than more instructions.
- **Task:** τ²-bench retail. The agent talks to a simulated customer, looks up users, orders and products through
  MCP tools, and performs write actions (cancel/modify pending orders, return/exchange delivered orders, modify
  address or payment) according to the retail policy.
- **Scoring:** a rollout passes only if the final database state equals the gold state AND every required piece of
  information was communicated to the user. Score is pass rate over search tasks × rollouts.
- **Harness = one Python file** defining `build_agent(base_dir, llm)` that returns an `openhands.sdk.Agent`. See
  `candidates/base.py`, the seed harness. The search space is arbitrary Python code: the system prompt, new tools
  (e.g. ones wrapping or validating existing ones), pre/post tool hooks that block or rewrite calls, condensers,
  agent context, and anything else the SDK allows.

## Files
- `evolution_summary.jsonl`: one row per candidate: iteration, name, parent, hypothesis, search PASS %, delta.
- `frontier_val.json`: the best candidate, and the best candidate for each task.
- `evals/<name>/summary.json`: per task: τ² task id, scores, grader feedback (e.g. "database state does not match",
  "missing communicated info: 22.55") and `trace_md`, the absolute path to the full trace of each rollout.
  **Reading traces is the most important step.** Compare failed and passed rollouts of the same task.
- `candidates/<name>.py`: source of every candidate.
- `docs/`: SDK reference (`sdk_reference.md`, `sdk_reference_details/`: tools, hooks, agent context, condensers),
  `adaptation.md` (a catalogue of adaptations for small-model failures) and `read_trajectory.md`.
- Retail policy: `$TAU2_DIR/data/tau2/domains/retail/policy.md`. Tool implementations:
  `$TAU2_DIR/src/tau2/domains/retail/tools.py` (TAU2_DIR is in the environment; if not, ~/harness-work/tau2-bench).
  The MCP server wrapper is `src/task_setups/tau2_retail_mcp_server.py` in the repo root, which is five levels
  above this directory (`../../../../..`).

Read only these files and the trace paths listed in `evals/*/summary.json`. **Do not open anything else under
`results/`** (other rollout directories hold held-out test runs).

## Constraints
- Produce exactly ONE new candidate per iteration. Never declare the search finished.
- **No task-specific hints.** Never mention specific customers, order ids, item ids, product names, prices or
  scenarios from the traces in code, prompts or comments. A rule must help across many unseen customer requests.
  The test: would a support-team lead put this in an SOP for all agents?
- **One mechanism per candidate.** Each candidate tests one falsifiable hypothesis about a failure mode you saw in
  traces. If you think "and also…", that is another candidate for a later iteration.
- Start from the best candidate (or another one if your hypothesis needs it). Copy its code into the new file;
  never import from other candidate files.
- **May:** create `candidates/<new_name>.py`, and write `pending_eval.json`.
- **May not:** edit existing candidates, `meta_harness.py`, `SKILL.md`, `evals/`, the summary or frontier files, or
  anything outside this directory.
- The `build_agent(base_dir, llm)` signature must stay. It must write the system prompt file under `base_dir` and use
  `get_mcp_config(base_dir)` from `src.task_setups.tau2_retail`, as the base does.

## Workflow
1. Read `evolution_summary.jsonl` and `frontier_val.json`: what has been tried and what helped or hurt.
2. Pick failing tasks of the best candidate and read their traces (and passing traces of the same task from other
   candidates when they exist). Find the step where the agent went wrong and why.
3. State a hypothesis: a failure mode seen in several tasks, and one mechanism that would fix it.
4. Write `candidates/<new_name>.py` (snake_case, 3–40 characters, new name).
5. Check that it imports:
   `cd ../../../../.. && .venv/bin/python -c "import importlib.util as u,sys; s=u.spec_from_file_location('m',sys.argv[1]); m=u.module_from_spec(s); s.loader.exec_module(m); print(callable(m.build_agent))" <abs path of your file>`
6. Write `pending_eval.json`:
```json
{"candidates": [{"name": "<new_name>", "parent": "<candidate you started from>",
  "hypothesis": "<falsifiable claim, with the failure mode and how many search tasks show it>",
  "changes": "<what you changed>"}]}
```
Finish with one line: `CANDIDATE: <new_name>`.
