# Harness optimisation for a ~30B local model on τ²-bench

Can automated harness optimisation make a ~30B local model (Qwen3-32B-AWQ on vLLM) accurate on SOP-driven customer
service? τ²-bench retail and airline stand in for a real domain.

## Finished
| Folder | Method | Result (retail, 40 held-out test tasks × 3, PASS) |
|---|---|---|
| [archive-slm/](archive-slm/) | GEPA + Claude proposer (arXiv 2607.08938, *Better Harnesses, Smaller Models*) | base 50.0% → **84.2%**, all 114 tasks 53.8% → 77.5% |

Conclusion, numbers and how to rerun: [archive-slm/CLOSED.md](archive-slm/CLOSED.md). Setup and commands:
[archive-slm/README.md](archive-slm/README.md). Run them from inside `archive-slm/`.

## In progress
[metaharness/](metaharness/README.md) implements Meta-Harness (arXiv 2603.28052). A coding-agent proposer reads every
earlier harness's code, scores and traces from a filesystem. It is compared with GEPA on the same 40 retail test tasks,
with the same executor and user simulator.
