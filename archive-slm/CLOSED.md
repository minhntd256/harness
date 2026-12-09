# SLM harness adaptation (GEPA): closed 2026-12-09

This folder tests arXiv 2607.08938 (*Better Harnesses, Smaller Models*, github.com/malusamayo/slm-harness-adaptation)
on τ²-bench. The executor is a local Qwen3-32B-AWQ served by vLLM. The proposer is Claude Opus through `claude -p`,
and GEPA does the search. Work ran from 2026-12-01 to 2026-12-08. Full details are in [notes/LOG.md](notes/LOG.md).

## Conclusion: the method works with a ~30B model
Retail used Claude Sonnet as the user simulator, max_time 900 and 3 rollouts per task. PASS means score == 1.

| Split | Base PASS | GEPA (`harnesses/retailbest.py`) PASS | Base pass^3 | GEPA pass^3 |
|---|---|---|---|---|
| Test (40, held out) | 50.0% | **84.2%** | 25.0% | **62.5%** |
| Train (74) | 55.9% | 73.9% | 28.4% | 56.8% |
| All (114) | 53.8% | **77.5%** | 27.2% | **58.8%** |

- **Per task, all 114:** 64 better, 13 worse, sign test p ≈ 3e-9. Tasks passing 0/3 fell from 23 to 6.
- **No overfitting:** the held-out test score is higher than the train score.
- **Earlier test-only run:** base 61.7% vs GEPA 81.7%. Base varies a lot between runs (74 → 60 passes out of
  120); GEPA is stable (98 → 101).
- **Airline** (vLLM user simulator, 20 test tasks): base 36.7% vs GEPA v2 45.0%. The gain is smaller and within
  noise.
- **Why it works:** the harness is code, not prose. Pre-tool hooks (`confirm_gate`, `order_id_gate`,
  `transfer_gate`) block policy violations that a 32B model makes anyway. A `search_variants` tool finds the
  right item variant. Contrast this with the closed Harness² attempt, whose prose rules were ignored.

## Running it from here
Everything still runs from this folder. `scripts/env.sh` resolves paths relative to itself and reads
`archive-slm/config.env`, which is gitignored. Logs go to `archive-slm/logs/`.
```bash
cd archive-slm && bash setup.sh          # or: bash archive-slm/scripts/20_eval_harness.sh ...
```
The upstream clone with its results and rollouts stays in WSL at `~/slm-harness-adaptation`, and tau2-bench
at `~/harness-work/tau2-bench`.

## Next step
Meta-Harness (arXiv 2603.28052): a coding-agent proposer reads the code, scores and raw traces of every earlier
harness from a filesystem, with no GEPA minibatch or Pareto selection. It will be compared with GEPA on the same
40 retail test tasks.
