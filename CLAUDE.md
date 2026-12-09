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

## Status
- **SLM adaptation (GEPA) is closed (2026-12-09)** and archived in `archive-slm/`. It worked: retail test PASS went
  from 50.0% to 84.2%. See `archive-slm/CLOSED.md`. Its scripts still run from that folder.
- **Now: Meta-Harness** (arXiv 2603.28052) in `metaharness/` (README there), compared with GEPA on the same 40 retail test
  tasks. `metaharness/plumbing_test.sh` checks the loop with a stub proposer; the user runs `metaharness/run.sh`.

## Layout
- `archive-slm/setup.sh` + `archive-slm/config.env` (from `config.env.example`) set everything up: they clone the
  upstream repo and tau2-bench at pinned commits, apply `patches/`, build the venv, `.env`, data and the Docker
  image. See archive-slm/README.md.
- `archive-slm/scripts/env.sh` is sourced by every script for paths. It is relative to itself.
- Third-party code changes are only ever made as `patches/NNN-*.patch`, and each one is explained in the LOG.
  Never edit the upstream clone without recording a patch.
- `archive-slm/notes/LOG.md` is the log of the GEPA work: setup decisions, patches and results.
- Executor and user simulator: a local vLLM server whose model is served as `local-agent`. Improver (meta agent):
  Claude through `claude -p` (Opus, effort medium) on a Claude subscription. The usage limits apply and the proposer
  waits them out. The paper's executor is Qwen3-Coder-30B-A3B; this project uses Qwen3-32B-AWQ.

## Working rules
- Verify commands before handing them over, because runs are hours long. `archive-slm/scripts/90_plumbing_test.sh` tests
  the optimisation loop without spending Claude usage.
- Optimisation launches `claude --dangerously-skip-permissions`; the human runs the optimisation scripts.
