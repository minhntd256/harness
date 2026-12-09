# LOG: SLM harness adaptation on τ²

## 2026-12-01: setup
- Code: `~/slm-harness-adaptation` (github.com/malusamayo/slm-harness-adaptation @ 2d31e17).
  software-agent-sdk @ 89c21968. The submodule URL was switched from SSH to HTTPS.
- Docker Engine 29.10.1 installed in WSL with `scripts/01_install_docker.sh`. The user is in the docker group.
- venv built with `uv sync` (Python 3.14.10). Dependency fixes:
  - **patches/001-deps-pin-and-audioop.patch**:
    - `[tool.uv] exclude-newer = 2026-09-05` keeps dependencies at the repo's last-push date. Without it,
      newer agent-client-protocol releases break the SDK imports (`acp.helpers`).
    - Adds `audioop-lts`, because tau2 imports `audioop`, which Python 3.13+ removed.
  - **patches/002-sdk-lmnr-rollout-entrypoint.patch**: the SDK passes `rollout_entrypoint` to `lmnr.observe`, and no
    released lmnr (≤0.9.4) accepts it. The patch passes it only when the value is true.
- `configs/models.yaml` (gitignored upstream): `local-agent` → `openai/local-agent` at `VLLM_BASE_URL`, cost 0.
- `.env` (repo root, mode 600) sets VLLM_BASE_URL/KEY, `TAU2_BENCH_PATH=~/harness-work/tau2-bench` (commit 768f3d8f) and
  `TAU2_USER_SIM_MODEL=openai/local-agent`. `TAU2_USER_SIM_LLM_ARGS` sets temperature 0, max_tokens 8192, timeout 300 and
  num_retries 1. Thinking stays on, because the archive showed Qwen only emits STOP with thinking.
- `data/tau2_airline.json` is not shipped, so `scripts/10_make_tau2_data.py` builds it: 50 examples, train 30
  (indices 0–29) and then test 20 (indices 30–49). GEPA optimises on the first `max_examples`, so test tasks stay unseen.
- **patches/003-claude-cli-proposer.patch**: setting `--reflection_lm claude-cli-<model>` makes the proposer run
  `claude -p` (on the subscription) in the GEPA workspace instead of an OpenHands agent.
  - Validation errors are fed back with `--resume`.
  - When the quota runs out, it sleeps until the reset.
  - Applied by `setup.sh` (which applies every file in patches/).
- **patches/004-tau2-eval-substring-scorer.patch**: newer tau2 requires `scoring=` on CommunicateEvaluator, so the
  patch passes `CommunicateScoring(scorer="substring")`.
- The repo's score is the mean of DB and COMMUNICATE, so a wrong DB still earns 0.5. GEPA optimises on that score,
  as in the paper. **For base vs optimised we report τ² PASS (score == 1)**; `21_summarize.py` prints both numbers.

## Results (airline test split, 20 tasks × 3, Qwen3-32B-AWQ executor and user simulator)
| harness | PASS | repo mean | note |
|---|---|---|---|
| base (2026-12-01) | 38.3% (23/60) | 66.7% | 1 rollout timed out at 600 s; 13 tasks never pass; 7 tasks pass 3/3 |
| optimised (GEPA seed1, best = iter-3 candidate, 2026-12-02) | 43.3% (26/60) | 69.2% | 6 rollouts timed out at 600 s (base: 2) |
| base, max_time 900 (2026-12-02) | 36.7% (22/60) | 65.8% | |
| GEPA v2 best, max_time 900 (2026-12-02) | **45.0% (27/60)** | 70.0% | see "v2 run" below |
| GEPA seed1 best, max_time 900 (2026-12-02) | 38.3% (23/60) | 66.7% | the seed1 gain at 600 s did not hold |

- **patches/005-adapter-reflective-dataset-shadowing.patch** fixes an upstream bug in
  `AgentOptimizationAdapter.make_reflective_dataset`.
  - The loop overwrote the returned `result` dict with each rollout's result, so GEPA crashed with
    "dictionary update sequence element #0 has length 1" and the proposer never ran.
  - Found with a fake `claude` (`scripts/stub/claude`, test script `scripts/tmp/stubtest.sh`).
- The smoke profile of `30_optimize.sh` now uses the same 20 tasks and tag as full, with a $3 budget.
  - Reason: with 4 easy train tasks, GEPA skips any minibatch where every score is perfect, so the proposer never runs.
- Two things the plumbing test showed:
  - `validate_agent_candidate` starts the tau2 MCP server on the host through `uv`, so `uv` must be on PATH. `30_optimize.sh` already adds `~/.local/bin`.
  - On resume, `gepa_state.bin` holds pickled tau2 objects, so tau2 must be importable before it loads. Without that the run fails with `ModuleNotFoundError: tau2`. Fixed by exporting `PYTHONPATH=~/harness-work/tau2-bench/src` in `30_optimize.sh`.
- The plumbing test passed end to end with the fake claude: proposer → validation → minibatch eval → resume.
  - On resume the cost tracker restarts from $0 (it is not restored), and iteration folders are numbered again from iter_01.
  - `--agent_file` takes a host path; runner.py mounts it into the container at `/workspace/_agent_config.py`.

### Optimisation run, seed1 (2026-12-01 15:11 → 2026-12-02 01:40, ~10.5 h, notional $18.5 of the $20 budget, no quota waits)
- There were 25 Claude proposals. 15 of them passed the minibatch and were scored on the full val set (10 tasks × 1).
  - Val score: base 0.50. The best was 0.65, already found at iteration 3. Nothing beat it afterwards, and later candidates scored 0.50–0.65.
- The best candidate changes the prompt only:
  - a step-by-step procedure;
  - domain arithmetic (per-passenger prices, bag allowance);
  - exact tool argument formats;
  - a rule never to answer in plain text.
- Later candidates added code guards (payment id and itinerary checks), but none scored higher on val.
- The final summary step crashed in `_find_best_candidate_record`: no memory record carries `val_score == 0.65`. `best_config.py` and
  `all_candidates/` were already written. Suspect: the claude-cli proposer path (patch 003) never sets
  `val_score` on memory records, so the proposer may not see the scores of past proposals. This needs checking.
- Test split, paired by task, against base:
  - better: task 4 (+1), task 12 (+2), task 16 (+2);
  - worse: task 0 (−2);
  - same: the 16 other tasks.
  - Net +3/60, i.e. +5 points. A sign test over the 4 tasks that changed is far from significant.
  - 11 tasks still pass 0/3 in both harnesses.

## 2026-12-02: v2 setup
- **patches/006-adapter-phase-tracking.patch**: gepa 0.1.4 passes `capture_traces=True` for child and valset evals too,
  so the upstream adapter treated every eval as a "reflection" pass. As a result:
  - `record_outcome` and `record_val_score` never ran, and the proposer memory held no scores. In seed1 all 25
    proposals had a null subsample/val score, so Claude never saw which past proposals won.
  - The final summary step crashed.
  - The fix tracks the phase from the proposed candidate's hash: proposed → `candidate` → `valset`.
- The v2 profile of `30_optimize.sh`:
  - 15 reflection tasks plus 15 val tasks × 2 copies, giving 2 rollouts per val task (`scripts/11_make_gepa_v2_data.py`). All tasks come from the train split.
  - `--max_time 900` and `--agent_batch_size 6`.
- Test evals now use max_time 900 (run_test.yaml). Base and both optimised harnesses are re-evaluated at 900 so the comparison is fair.
- `scripts/32_overnight_v2.sh` chains four steps: wait for the plumbing test, check that patch 006 records scores, run v2, then run the three test evals.

### v2 run (2026-12-02 04:16 → 19:17, ~15 h, 32 iterations, stopped at the $20 notional budget)
- Patch 006 worked in the real run: every proposal has a subsample score, and accepted ones have a val score.
- Val (15 train tasks × 2 rollouts, repo partial-credit mean): base 0.80, best 0.85 (program 8). 12 programs reached val.
  - The v2 val set is much easier than seed1's (base 0.80 vs 0.50), so there was little room to show gains.
  - One memory record (iteration 10) shows val 1.0 while GEPA reports best 0.85. Not yet checked.
- Test split at max_time 900, per task (rollouts passed out of 3), v2best vs base900:
  - better: tasks 2, 7, 8, 9, 12, 16 (+1 each), 18 (+1);
  - worse: task 6 (−2);
  - net +5/60 (36.7% → 45.0%). Sign test over the 8 tasks that changed: 7 up, 1 down, two-sided p ≈ 0.07.
  - Almost every gain is 0/3 → 1/3 on a hard task, i.e. more consistent than before only at the margin.
  - Tasks 4, 5, 11, 14, 15, 17 fail 0/3 under all three harnesses.
- seed1best at 900 s: 38.3%, same as base. Its earlier +5 points at 600 s was noise.
- Verdict so far: a small, not yet significant gain (~+8 points) from ~$20 of Claude proposals per run. Far from
  "high accuracy": the 32B executor still fails 55% of test rollouts.

## 2026-12-03: Claude as user simulator, retail domain
- `scripts/claude_user_proxy.py`: an OpenAI-compatible `/v1/chat/completions` server that answers with one `claude -p`
  call per user turn (Sonnet 5.5, effort low, no tools, no session, no settings/MCP, empty temp dir). It runs on the
  Claude subscription, not an API key. The tau2 system prompt becomes `--system-prompt-file`; the role-flipped history
  is rendered as an AGENT/CUSTOMER transcript. ~2 s per turn.
- `scripts/22_eval_claude_user.sh` starts the proxy on the docker bridge (172.17.0.1:8787), switches `.env`'s user
  simulator to `openai/claude-user` for the run (the original `.env` is restored on exit, since `src.utils` loads
  `.env` with override=True), and runs `20_eval_harness.sh`. A usage-limit error is logged to
  `logs/claude-user-quota-*.txt` and flagged, because those rollouts are then invalid.
- Smoke tests (airline 1 task, retail 2 tasks): the simulated customer follows its scenario, including mid-call changes
  of mind, and ends with `###STOP###` / `###TRANSFER###`. Failures seen were agent errors (unwarranted certificate,
  exchange without confirmation).
- **patches/007-tau2-retail.patch** adds task `tau2_retail`, ported from `tau2_airline`: setup, MCP server with the 16
  retail tools, eval, seed agent code, runner mount, `tasks/tau2_retail/` (policy = tau2 retail policy.md). It reuses
  the `tau2_airline:latest` image (the image is generic; tau2-bench is mounted).
  - Scoring: tasks at this tau2 commit have reward_basis DB + NL_ASSERTION (an LLM judge, marked WIP in tau2). We score
    DB, plus COMMUNICATE when the task lists communicate_info; NL assertions are not scored. PASS = all of these met.
  - Data: 74 train, 40 test (`data/tau2_retail.json`, `data/tau2_retail_test.json`). `20_eval_harness.sh` takes `DOMAIN=retail`.
  - setup.sh on a fresh clone applies 001-007 and reproduces the live `src/` and data exactly.
- **Retail baseline, Claude (Sonnet 5.5) as user simulator, 40 test tasks × 3, max_time 900 (2026-12-03 02:08 → 04:11):
  PASS 61.7% (74/120)**, repo mean 65.8%. 672 proxy calls, 0 errors. 11 tasks pass 3/3, 5 tasks pass 0/3.
  The overnight chain `33_overnight_retail.sh` (plumbing test → GEPA retail → test eval) starts after it.

### Retail GEPA run, Claude user simulator (`30_optimize.sh retail`, 2026-12-03 04:26 → 16:04, 32 iterations, ~$18.7 notional)
- Val (15 train tasks × 2 rollouts, repo score): base 0.62, best 0.83 (program 5, found by iteration 21). No usage-limit hits.
- The best harness (`gepa/cu_v2_seed1/eval/retailbest.py`, 450 lines) changes code, not just the prompt:
  - a rewritten procedure prompt;
  - a custom `search_variants` tool for finding replacement items;
  - pre-tool hooks: write tools are blocked until the user has confirmed, order ids must be well formed, and transfers are gated.
- **Test (40 tasks × 3, Claude user, max_time 900): base 61.7% (74/120) → optimised 81.7% (98/120).**
  - Per task: 21 better, 4 worse, 15 same. Sign test two-sided p ≈ 0.001.
  - Tasks passing 3/3: 11 → 25. Tasks passing 0/3: 5 → 0.
- Caveats: NL assertions are not scored (see patch 007), and the user simulator is Claude in both arms (same for base
  and optimised, so the comparison is fair).

## Interactive demo (2026-12-03)
- `scripts/40_demo_web.sh` + `demo_web.py` + `demo_web.html`: a human plays the τ² retail customer in a browser
  (http://localhost:8080) against the base or optimised (`retailbest.py`) harness. Same pipeline as the test evals
  (src.collect + src.evaluate, 1 task × 1 rollout, max_time 3600); only the user simulator is replaced by an
  OpenAI-compatible endpoint on 172.17.0.1:8787 that waits for the human. `.env` is swapped while it runs and restored on exit.
- Each human turn must arrive within ~270 s (OpenHands MCP tool timeout is 300 s); after that the run ends with ###STOP###.
- Tool calls are read live from the rollout's `trajectory.json`. Runs land in `rollouts/demo_<stamp>[_retailbest]`.
- End-to-end check: task 5, optimised harness, scripted customer: 5 turns, ~5 min, scored FAIL (the agent took
  "only exchange the lamp" as a go-ahead and exchanged it). Plumbing OK; result parsing fixed for python-tagged YAML.
- Suggested replies: on each human turn the demo asks Claude (same `render` + `call_claude` as `claude_user_proxy.py`,
  Sonnet, effort low) for the customer's next line and pre-fills the input; the human can send, edit, re-roll (↻) or
  type their own. One `claude -p` call per turn (~3–5 s).
- Pre-warming: the page keeps one "warm" run of the selected task + harness; its greeting request is held, so Start is
  instant. A held greeting is released after WARM_HOLD (150 s, under the 300 s MCP timeout) and a fresh warm run started,
  only while the page is polling (IDLE_STOP 300 s). The launcher opens the browser (NO_BROWSER=1 to skip).
- Checks: warm ready in ~34 s; Start → customer turn in 0 s; task 9 optimised with Claude suggestions sent as-is: PASS.
  Recycling with WARM_HOLD=20: new warm run ready ~30 s after release; no collect processes left after Ctrl+C.
- Bug (seen with two tabs open, e.g. via ngrok): customer requests were routed to runs by matching the scenario text, which
  failed when a warm run of another task was waiting too; the active run got ###STOP### and a suggestion from the other
  task. Fix: each run gets its own TAU2_USER_SIM_LLM_ARGS with api_base .../v1/run/<id> (passed in the collect env), and
  requests are routed by that id. demo_web.py drops the global TAU2_USER_SIM_LLM_ARGS line from the demo's temporary .env,
  because src.utils' load_dotenv(override=True) would otherwise override the per-run value. litellm keeps the path
  (checked: hits /v1/run/7/chat/completions).
- Auto-end: if the human sends the closing line from a "scenario complete" suggestion, the agent's next message is
  answered with ###STOP### (as the τ² user simulator does), so the run is scored without pressing End.

## Full retail set, SLM only (2026-12-07 14:01 → 12-08 02:22)
- All 114 retail tasks (74 train + 40 test) × 3, Claude Sonnet 5.5 as user simulator, max_time 900.
  `SPLIT=all DOMAIN=retail bash scripts/22_eval_claude_user.sh cu_all_base "cu_all_t900:<retailbest.py>"`.
  New: `SPLIT=all` in 20_eval_harness.sh (config `run_all.yaml`, written by setup.sh); 21_summarize.py takes the
  data file and prints PASS and pass^k per split.

| split | base PASS | optimised PASS | base pass^3 | optimised pass^3 |
|---|---|---|---|---|
| test (40, held out) | 50.0% | **84.2%** | 25.0% (10/40) | **62.5% (25/40)** |
| train (74, seen in optimisation) | 55.9% | **73.9%** | 28.4% (21/74) | **56.8% (42/74)** |
| all (114) | 53.8% | **77.5%** | 27.2% (31/114) | **58.8% (67/114)** |

- Per task, all 114: 64 better, 13 worse, 37 same; sign test p ≈ 3e-9 (test: 28/3/9, p ≈ 5e-6; train: 36/10/28,
  p ≈ 2e-4). Tasks passing 0/3: 23 → 6.
- The optimised harness does better on test than on train, so the train numbers show no sign of overfitting gain.
- Run-to-run variance on the 40 test tasks (this run vs the 12-03 run): base 74/120 → 60/120 (25 tasks changed),
  optimised 98/120 → 101/120 (15 changed). The base is much less stable; compare arms within one run.
- Infrastructure: 4189 user-simulator calls, 3 errors (529 Overloaded at 16:22, recovered by retry; no rollout
  affected), no usage-limit hits. Two base rollouts ended "Remote conversation got stuck" (agent loops: real fails).
