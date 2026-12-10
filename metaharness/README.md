# Meta-Harness on τ² retail

This folder implements Meta-Harness (arXiv 2603.28052, [code](https://github.com/stanford-iris-lab/meta-harness), MIT)
for the τ² retail agent. It is compared with GEPA, which was the archived run in [../archive-slm](../archive-slm/CLOSED.md).

Everything matches the GEPA retail run except the search method:
- **Executor:** Qwen3-32B-AWQ on vLLM.
- **User simulator:** Claude Sonnet.
- **Proposer:** Claude Opus via `claude -p`, effort medium.
- **Seed harness:** the same one GEPA started from.
- **Data:** the same train tasks for search and the same 40 held-out test tasks, with `max_time` 900.

| | GEPA (archive-slm) | Meta-Harness (here) |
|---|---|---|
| Proposer sees | reflection on a 3-task minibatch, plus a memory of past proposals | the code, per-task scores and full traces of every earlier candidate, from the filesystem |
| Candidate selection | Pareto front, parent sampling | the proposer chooses the parent itself |
| Evaluation | full validation only if the child beats its parent on the minibatch | every candidate on all search tasks |

## Loop (`meta_harness.py`)
1. **Iteration 0:** evaluate the seed harness `base` on the search set. The search set is the first 30 train tasks,
   which are the same 30 GEPA used, with 2 rollouts each.
2. **Each later iteration:**
   - `claude -p` (Opus) runs in the run directory with [SKILL.md](SKILL.md) as its instructions. It writes one new
     `candidates/<name>.py` and `pending_eval.json`.
   - The loop import-checks the candidate, evaluates it on the search set, and appends a row to
     `evolution_summary.jsonl`.
3. **At the end:** the best candidate on the search set is copied to `best.py`. Test tasks are never evaluated
   inside the loop.

The run directory, which is the proposer's workspace, is
`$REPO_DIR/results/tau2_retail/local-agent_default/metaharness/<run>/`. It holds:
- `candidates/`
- `evals/<name>/summary.json`, with per-task scores, grader feedback and trace paths
- `evolution_summary.jsonl`
- `frontier_val.json`
- `proposer_logs/`
- `eval.log`
- `docs/`, the SDK docs that the GEPA proposer also had

## Run
vLLM must be running. Run these commands yourself, because they launch `claude --dangerously-skip-permissions`.
```bash
bash metaharness/plumbing_test.sh            # stub proposer, 2 tasks x 1: checks the loop (~15 min)
bash metaharness/run.sh                      # run r1: base + 20 proposals, 30 tasks x 2 (~1 h per candidate)
bash metaharness/run.sh --iterations 5       # r1 up to iteration 5 in total (resumes if started)
```
- Ctrl+C is safe. Rerunning the same command resumes. `--iterations` is the total, not the number of new proposals.
- **User-simulator usage limit:** if the Claude user simulator hits a limit during an evaluation, that
  candidate's rollouts are discarded and the evaluation is retried after 30 minutes.
- **Proposer usage limit:** the proposer waits for the limit to reset.

Test the best candidate on the 40 held-out tasks × 3 with the same pipeline as GEPA. The loop prints this command at
the end:
```bash
cd archive-slm && DOMAIN=retail bash scripts/22_eval_claude_user.sh \
  "mh_r1_t900:results/tau2_retail/local-agent_default/metaharness/r1/best.py"
```
For comparison, GEPA reached 84.2% on the test set and base reached 50.0%, both from the 114-task run.

## Resume on another machine
`state/r1/` is a snapshot of run r1 made with `save_state.sh`. It holds candidates, summaries, proposer logs and
the raw traces, but not the 1.8 GB of rollout DB copies or eval.log. `evolution_summary.jsonl` inside it shows how
far the run got.
```bash
bash metaharness/save_state.sh r1      # owner: after stopping the run, then commit and push metaharness/state
```
To continue on another machine, first set up with `archive-slm/setup.sh` (see archive-slm/README.md), log in to
`claude`, and start vLLM. Then run:
```bash
bash /mnt/d/Harness/metaharness/resume_state.sh r1   # copies the snapshot into the upstream clone, fixes paths
bash /mnt/d/Harness/metaharness/run.sh --run r1      # evaluates the pending candidate, then continues to iteration 20
```
Replace `/mnt/d/Harness` with your clone's path. The usage limits of the Claude account on that machine apply.
