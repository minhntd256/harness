# Harness adaptation for a ~30B model on τ²-bench

> **Archived on 2026-12-09.** Conclusion and numbers: [CLOSED.md](CLOSED.md). Run all commands below from this
> folder (`cd archive-slm`). Paths such as `scripts/...` and `setup.sh` are relative to it.

Does **automated harness adaptation** (arXiv 2607.08938, *Better Harnesses, Smaller Models*;
[code](https://github.com/malusamayo/slm-harness-adaptation)) make a ~30B local model accurate on SOP-driven
customer service? It is tested here on τ²-bench airline and retail.

- **Executor:** a local vLLM server, currently Qwen3-32B-AWQ.
- **User simulator:** the same vLLM model (airline), or Claude Sonnet through `claude -p` (retail).
- **Optimiser (proposer):** Claude Code (`claude -p`, Opus), which rewrites the agent's harness code. That code covers the prompt, tool guards, hooks and context handling.
- **Search:** GEPA.

This repo holds only the glue: a setup script, patches to the upstream code, run scripts, the best harnesses found
and a log. The upstream repos are cloned at pinned commits by `setup.sh`.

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
- An OpenAI-compatible vLLM endpoint serving the model as `local-agent`, with tool calling on (see
  [Serving the model](#serving-the-model)).
- A GPU for vLLM. Qwen3-32B-AWQ with 64k context fits on one A100 40GB.
- The [Claude Code](https://docs.claude.com/claude-code) CLI, logged in, for optimisation, the Claude user
  simulator and the demo's suggested replies. Plain evals with the vLLM user simulator don't need it.

## Serving the model
This is the command used for every result here, on one A100 40GB:
```bash
vllm serve Qwen/Qwen3-32B-AWQ \
  --served-model-name local-agent gpt-local-judge \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 65536 \
  --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":32768}}' \
  --gpu-memory-utilization 0.92 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --enable-prefix-caching
```
- `local-agent` is the name the configs use. `gpt-local-judge` is only an alias, and nothing here needs it.
- `--enable-auto-tool-choice --tool-call-parser hermes` is required: without it the agent cannot call tools.
- YaRN with factor 2 stretches Qwen3's native 32k context to 64k, which long conversations need.
- Set `VLLM_BASE_URL` in `config.env` to `http://<host>:8000/v1`. If the GPU node is not reachable directly, use an
  SSH tunnel, for example `ssh -L 8000:<gpu-node>:8000 <login-node>`, and then `http://localhost:8000/v1`.

To check that tool calling works:
```bash
curl -s "$VLLM_BASE_URL/chat/completions" -H 'Content-Type: application/json' -d '{"model":"local-agent",
  "messages":[{"role":"user","content":"Look up order #W123"}],
  "tools":[{"type":"function","function":{"name":"get_order_details",
    "parameters":{"type":"object","properties":{"order_id":{"type":"string"}}}}}]}' | grep -o '"tool_calls"'
```
It should print `"tool_calls"`.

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
5. Builds the data: airline 30 train and 20 test tasks, retail 74 train and 40 test tasks.
6. Copies the best harnesses from `harnesses/` into `results/`, where the scripts below expect them.
7. Builds the `tau2_airline` Docker image, which retail uses too.

## Run
```bash
bash scripts/20_eval_harness.sh base_test                 # baseline on the test split (~1 h, no Claude)
bash scripts/90_plumbing_test.sh                          # optional: test the optimisation loop with a fake claude
bash scripts/30_optimize.sh full                          # optimise on train tasks (hours; uses Claude usage)
bash scripts/20_eval_harness.sh opt_test \
  results/tau2_airline/local-agent_default/gepa/v2_seed1/eval/v2best.py   # evaluate the best harness (from harnesses/)
```
Each run prints the PASS rate, where a rollout passes only if both the DB check and the communication check pass.
Logs go to `logs/`.

**Retail, with Claude as the user simulator** (harness paths are relative to the upstream clone, which the scripts
`cd` into):
```bash
G=results/tau2_retail/local-agent_default/gepa
DOMAIN=retail bash scripts/22_eval_claude_user.sh cu_base                            # base, 40 test tasks x 3
DOMAIN=retail bash scripts/22_eval_claude_user.sh "cu_t900:$G/cu_v2_seed1/eval/retailbest.py"   # best harness
bash scripts/91_plumbing_retail.sh      # optional: test the retail optimisation loop with a fake claude
bash scripts/33_overnight_retail.sh     # plumbing test, optimise retail, evaluate the new best (hours; Claude usage)
```
**Interactive demo:** you play the retail customer in a browser, against the base or the optimised harness, with
the same pipeline and scoring as the evals. Claude suggests a reply that follows the task's scenario at each turn.
```bash
bash scripts/40_demo_web.sh             # then open http://localhost:8080; Ctrl+C once to stop
```
While it runs, `.env`'s user simulator points at the demo, and the original `.env` is restored on exit.

## Best harnesses
`harnesses/retailbest.py` (retail, 81.7%) and `harnesses/v2best.py` (airline, 45.0%) are the GEPA winners used
in the results above. Each is a Python file that builds the agent: the prompt plus new tools and pre-tool hooks
(for example, write tools are blocked until the customer has confirmed).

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
harnesses/                     best harnesses found (retail, airline)
scripts/                       env.sh (paths), 10 data, 20 eval, 21 summary, 22 eval with Claude user,
                               30 optimise, 33 overnight retail, 40 demo, 90/91 plumbing tests, stub/claude
notes/LOG.md                   setup decisions, patches and results
```

## License
The upstream code is MIT, and the patches follow it.
