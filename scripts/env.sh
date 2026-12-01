# Sourced by every script. Reads config.env (repo root) and sets common paths and env vars.
HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$HARNESS_DIR/config.env" ]]; then set -a; . "$HARNESS_DIR/config.env"; set +a; fi
REPO_DIR="${REPO_DIR:-$HOME/slm-harness-adaptation}"   # upstream repo clone (patched)
TAU2_DIR="${TAU2_DIR:-$HOME/tau2-bench}"               # tau2-bench clone
LOGD="$HARNESS_DIR/logs"; mkdir -p "$LOGD"
export PATH="$HOME/.local/bin:$PATH" OPENHANDS_SUPPRESS_BANNER=1 UID
# GEPA resume unpickles gepa_state.bin, which holds tau2 objects -> tau2 must be importable up front.
export PYTHONPATH="$TAU2_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
