# Harness adaptation for a ~30B model on τ²-bench

Does **automated harness adaptation** (arXiv 2607.08938, *Better Harnesses, Smaller Models*;
[code](https://github.com/malusamayo/slm-harness-adaptation)) make a ~30B local model accurate on SOP-driven
customer service? It is tested here on τ²-bench airline.

- **Executor and user simulator:** a local vLLM server, currently Qwen3-32B-AWQ.
- **Optimiser (proposer):** Claude Code (`claude -p`, Opus), which rewrites the agent's harness code. That code covers the prompt, tool guards, hooks and context handling.
- **Search:** GEPA.

This repo holds only the glue: a setup script, patches to the upstream code, run scripts and a log. The upstream
repos are cloned at pinned commits by `setup.sh`.

## Results (airline, 20 held-out test tasks × 3 rollouts)
| harness | PASS (τ² standard) |
|---|---|
| base (max_time 600) | 38.3% (23/60) |
| GEPA seed1 (max_time 600) | 43.3% (26/60) |
| base (max_time 900) | 36.7% (22/60) |
| GEPA v2, proposer memory fixed (max_time 900) | **45.0% (27/60)** |
| GEPA seed1 (max_time 900) | 38.3% (23/60) |

**Retail** (40 held-out test tasks × 3, Claude Sonnet as user simulator, max_time 900):

| harness | PASS |
|---|---|
| base | 61.7% (74/120) |
| GEPA (retail profile, ~$18.7 notional) | **81.7% (98/120)** |

Details are in [notes/LOG.md](notes/LOG.md).

## Requirements
- Linux or WSL2. On WSL, keep the clones under `~/`, not `/mnt/*`.
- git, curl, patch, python3.
- Docker. On Ubuntu or WSL, `scripts/01_install_docker.sh` installs it.
- `uv`, which setup installs if it is missing.
- An OpenAI-compatible vLLM endpoint serving the model with `--served-model-name local-agent`. About 64k context is
  recommended.
- For optimisation only: the [Claude Code](https://docs.claude.com/claude-code) CLI, logged in.

## Setup
```bash
cp config.env.example config.env   # set VLLM_BASE_URL / VLLM_API_KEY (and clone dirs if you like)
bash setup.sh                      # idempotent; SKIP_DOCKER=1 to skip the image build
```
`setup.sh` does the following:
1. Clones `slm-harness-adaptation@2d31e17` with the submodule `software-agent-sdk@89c21968`, and `tau2-bench@768f3d8f`.
2. Applies `patches/001-007`.
3. Runs `uv sync`.
4. Writes `.env` and `configs/models.yaml`.
5. Builds the data: 30 train tasks, then 20 test tasks.
6. Builds the `tau2_airline` Docker image.

## Run
```bash
bash scripts/20_eval_harness.sh base_test                 # baseline on the test split (~1 h, no Claude)
bash scripts/90_plumbing_test.sh                          # optional: test the optimisation loop with a fake claude
bash scripts/30_optimize.sh full                          # optimise on train tasks (hours; uses Claude usage)
bash scripts/20_eval_harness.sh opt_test \
  results/tau2_airline/local-agent_default/gepa/seed1/shared/config/best_config.py   # evaluate the best harness
```
Each run prints the PASS rate, where a rollout passes only if both the DB check and the communication check pass.
Logs go to `logs/`.

## Patches to upstream
| # | change |
|---|---|
| 001 | Pins dependencies to 2026-09-05 (`exclude-newer`), because newer releases break the SDK imports. Adds `audioop-lts` for Python 3.14. |
| 002 | The SDK passes `rollout_entrypoint` to `lmnr.observe` only when it is true, because no lmnr release accepts it. |
| 003 | Adds a proposer backend `--reflection_lm claude-cli-<model>`, which runs `claude -p` in the GEPA workspace, retries failed validation through `--resume`, and waits out usage limits. |
| 004 | Uses the tau2 COMMUNICATE scorer `substring`, because newer tau2 requires an explicit scorer. |
| 005 | Fixes an upstream bug in `make_reflective_dataset`: a shadowed variable meant the proposer never ran. |
| 006 | Fixes phase tracking in the adapter: gepa 0.1.4 passes `capture_traces=True` for every eval, so candidate/val scores were never recorded in the proposer memory. |
| 007 | Adds the τ² **retail** domain as task `tau2_retail` (setup, MCP server, eval), ported from `tau2_airline`. Scores DB plus COMMUNICATE when listed; NL assertions are not scored. |

## Layout
```
setup.sh, config.env.example   one-shot setup
patches/                       changes to upstream, applied by setup.sh
scripts/                       env.sh (paths), 10 data, 20 eval, 21 summary, 30 optimise, 90 plumbing test, stub/claude
notes/LOG.md                   setup decisions, patches and results
```

## License
The upstream code is MIT, and the patches follow it.
