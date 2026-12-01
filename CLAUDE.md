# CLAUDE.md

Project: test whether **automated harness adaptation for small models** (arXiv 2607.08938, "Better Harnesses,
Smaller Models", code: github.com/malusamayo/slm-harness-adaptation, MIT) raises a ~30B local model's accuracy
on customer-service tasks. τ²-bench is the stand-in for a real SOP-driven customer-service domain: airline first,
then retail.

## Goal
Find out whether the method **works in practice**, meaning high accuracy with a ~30B model. Paper numbers don't
matter. Prefer more tasks and repeated rollouts over seeds. Always compare base and optimised harness on the
**same held-out tasks** (the 20 airline test tasks), with ≥3 rollouts per task, because single rollouts are too
noisy. Report the τ² PASS rate (score == 1), not the repo's partial-credit mean.

## Layout
- `setup.sh` + `config.env` (from `config.env.example`) set everything up: they clone the upstream repo and
  tau2-bench at pinned commits, apply `patches/`, build the venv, `.env`, data and the Docker image. See README.md.
- `scripts/env.sh` is sourced by every script for paths.
- Third-party code changes are only ever made as `patches/NNN-*.patch`, and each one is explained in `notes/LOG.md`.
  Never edit the upstream clone without recording a patch.
- `notes/LOG.md` is the running log: setup decisions, patches and results.
- Executor and user simulator: a local vLLM server whose model is served as `local-agent`. Improver (meta agent):
  Claude through `claude -p` (Opus, effort medium) on a Claude subscription. The usage limits apply and the proposer
  waits them out. The paper's executor is Qwen3-Coder-30B-A3B; this project uses Qwen3-32B-AWQ.

## Working rules
- Verify commands before handing them over, because runs are hours long. `scripts/90_plumbing_test.sh` tests the
  optimisation loop without spending Claude usage.
- Optimisation launches `claude --dangerously-skip-permissions`; the human runs `scripts/30_optimize.sh`.
