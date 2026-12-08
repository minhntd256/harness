#!/usr/bin/env bash
# One-shot setup on Linux / WSL2. Idempotent: safe to rerun.
#   1. cp config.env.example config.env  && edit it
#   2. bash setup.sh            (SKIP_DOCKER=1 bash setup.sh  skips the image build)
# Produces: patched upstream repo in $REPO_DIR, tau2-bench in $TAU2_DIR, venv, .env, data, docker image.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[[ -f "$HERE/config.env" ]] || { cp "$HERE/config.env.example" "$HERE/config.env"
  echo "Created config.env: fill in VLLM_BASE_URL / VLLM_API_KEY, then rerun."; exit 1; }
. "$HERE/scripts/env.sh"
: "${VLLM_BASE_URL:?set VLLM_BASE_URL in config.env}" "${VLLM_API_KEY:=EMPTY}"

REPO_URL=https://github.com/malusamayo/slm-harness-adaptation.git;  REPO_COMMIT=2d31e17
SDK_URL=https://github.com/malusamayo/software-agent-sdk.git;       SDK_COMMIT=89c21968
TAU2_URL=https://github.com/sierra-research/tau2-bench.git;         TAU2_COMMIT=768f3d8f
step() { echo; echo "== $*"; }

step "tools"
for t in git docker python3 curl patch; do command -v $t >/dev/null || { echo "missing: $t"; exit 1; }; done
docker info >/dev/null 2>&1 || { echo "docker daemon not reachable (see scripts/01_install_docker.sh)"; exit 1; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v claude >/dev/null || echo "note: 'claude' CLI not found; needed only for optimisation (npm i -g @anthropic-ai/claude-code, then log in)"

step "tau2-bench @ $TAU2_COMMIT -> $TAU2_DIR"
[[ -d "$TAU2_DIR/.git" ]] || git clone -q "$TAU2_URL" "$TAU2_DIR"
git -C "$TAU2_DIR" checkout -q "$TAU2_COMMIT"

step "slm-harness-adaptation @ $REPO_COMMIT -> $REPO_DIR"
[[ -d "$REPO_DIR/.git" ]] || git clone -q "$REPO_URL" "$REPO_DIR"
cd "$REPO_DIR"
git diff --quiet HEAD -- pyproject.toml src 2>/dev/null || echo "(repo already has local changes; assuming they are our patches)"
git -c advice.detachedHead=false checkout -q "$REPO_COMMIT"
git config submodule.software-agent-sdk.url "$SDK_URL"      # upstream .gitmodules uses SSH
git submodule update --init -q software-agent-sdk
git -C software-agent-sdk checkout -q "$SDK_COMMIT"

step "patches"
for p in "$HERE"/patches/*.patch; do
  if patch -p1 -R -s -f --dry-run < "$p" >/dev/null 2>&1; then echo "  already applied: $(basename "$p")"
  else patch -p1 -N -s < "$p" && echo "  applied: $(basename "$p")"; fi
done

step "venv (uv sync, Python 3.14)"
uv sync -q

step "config files"
mkdir -p configs
cat > configs/models.yaml <<'YAML'
# executor / user simulator on the vLLM server (values from .env)
models:
  - name: local-agent
    model: openai/local-agent
    api_base: ${VLLM_BASE_URL}
    api_key: ${VLLM_API_KEY}
    input_cost_per_token: 0
    output_cost_per_token: 0
YAML
umask 077
cat > .env <<ENV
VLLM_BASE_URL=$VLLM_BASE_URL
VLLM_API_KEY=$VLLM_API_KEY
TAU2_BENCH_PATH=$TAU2_DIR
TAU2_USER_SIM_MODEL=openai/local-agent
TAU2_USER_SIM_LLM_ARGS='{"api_base": "$VLLM_BASE_URL", "api_key": "$VLLM_API_KEY", "temperature": 0.0, "max_tokens": 8192, "timeout": 300, "num_retries": 1}'
ENV
umask 022
sed -e 's#^data_path:.*#data_path: "data/tau2_airline_test.json"#' -e 's#^model_name:.*#model_name: "local-agent"#' \
    -e 's#^max_examples:.*#max_examples: 20#' -e 's#^n_responses:.*#n_responses: 3#' \
    -e 's#^rollout_version:.*#rollout_version: base_test#' -e 's#^max_time:.*#max_time: 900#' \
    tasks/tau2_airline/run.yaml > tasks/tau2_airline/run_test.yaml
sed -e 's#^data_path:.*#data_path: "data/tau2_retail_test.json"#' -e 's#^model_name:.*#model_name: "local-agent"#' \
    -e 's#^max_examples:.*#max_examples: 40#' -e 's#^n_responses:.*#n_responses: 3#' \
    -e 's#^rollout_version:.*#rollout_version: base_test#' -e 's#^max_time:.*#max_time: 900#' \
    tasks/tau2_retail/run.yaml > tasks/tau2_retail/run_test.yaml
for pair in airline:50 retail:114; do   # every task, train + test (SPLIT=all in 20_eval_harness.sh)
  dom="${pair%%:*}"
  sed -e "s#^data_path:.*#data_path: \"data/tau2_$dom.json\"#" -e "s#^max_examples:.*#max_examples: ${pair#*:}#" \
      -e 's#^rollout_version:.*#rollout_version: base_all#' "tasks/tau2_$dom/run_test.yaml" > "tasks/tau2_$dom/run_all.yaml"
done

step "data (airline: 30 train then 20 test; retail: 74 train then 40 test)"
mkdir -p data
for dom in airline retail; do
  .venv/bin/python "$HERE/scripts/10_make_tau2_data.py" "$TAU2_DIR" "data/tau2_$dom.json" "$dom"
  .venv/bin/python - "$dom" <<'PY'
import json, sys
dom = sys.argv[1]
d = json.load(open(f"data/tau2_{dom}.json"))
test = [e for e in d if e["split"] == "test"]
json.dump(test, open(f"data/tau2_{dom}_test.json", "w"), indent=1)
print(f"  {dom}: {len(d)} examples, test file: {len(test)}")
PY
done

step "best harnesses from this repo (harnesses/) into results/, where the scripts expect them"
G=local-agent_default/gepa
for pair in "retailbest.py:results/tau2_retail/$G/cu_v2_seed1/eval" "v2best.py:results/tau2_airline/$G/v2_seed1/eval"; do
  f="${pair%%:*}"; dst="${pair#*:}"
  mkdir -p "$dst"
  if [[ -f "$dst/$f" ]]; then echo "  $dst/$f exists, kept"; else cp "$HERE/harnesses/$f" "$dst/$f" && echo "  $dst/$f"; fi
done

if [[ "${SKIP_DOCKER:-0}" != 1 ]]; then
  step "docker image tau2_airline:latest"
  docker compose build -q tau2_airline
fi

step "check vLLM"
if curl -sf -m 10 -H "Authorization: Bearer $VLLM_API_KEY" "$VLLM_BASE_URL/models" | grep -q local-agent; then
  echo "  vLLM serves local-agent: OK"
else echo "  WARNING: $VLLM_BASE_URL/models does not list 'local-agent' (server off or wrong --served-model-name)"; fi
echo; echo "Setup done. Baseline: bash scripts/20_eval_harness.sh base_test"
