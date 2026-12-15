#!/usr/bin/env bash
# Replay actual per-agent request JSONL against the real endpoint. Synthetic
# random-token benchmarks do not measure this simulator's grammar/prompt costs.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
Usage: MODEL=served-id REQUESTS_JSONL=pilot/group/requests.jsonl \
         MODEL_REVISION=commit SERVER_MANIFEST=launch.json bash scripts/benchmark_vllm.sh

For the fixed 4 x 30 study sweep use scripts/tune_vllm.py instead.
Input lines contain request_id, system, user, seed and optionally schema.
Each unique request is replayed separately; fewer than NUM_AGENTS source
requests is an error. Supply explicit DecisionRequest records and a schema.
The core simulator does not yet generate empirically qualified LLM requests.

Environment: VLLM_BASE_URL=http://127.0.0.1:8000/v1 NUM_AGENTS=30 ROUNDS=1
  BASE_URL                  Optional override of VLLM_BASE_URL (legacy alias)
  CONCURRENCY=4 REQUEST_TIMEOUT=120 RETRIES=0 MAX_TOKENS=1536 TEMPERATURE=0
  SCHEMA_JSON=path.json       Optional if every input audit row embeds schema
  BENCH_OUTPUT=runs/vllm_benchmark
  Ledger fixed at repository/runs/campaign-real-requests.db; no path override
  REQUEST_LIMIT=40000        Explicitly set 855105 to use the authorized research limit
  MODEL_REVISION             Required declared revision matching server manifest
  SERVER_MANIFEST            Required launch manifest matching primary pilot binding
  CHAT_TEMPLATE_KWARGS_JSON  Optional JSON, e.g. {"enable_thinking":false}
  VLLM_API_KEY               Optional endpoint API key; never written to audit
  PYTHON_BIN=python3

All replays share a cumulative allowance of 120 requests, including the fixed sweep.
Benchmark sends genuine generation requests, charged to the SAME real campaign
ledger, including failures. It has no mock/fallback mode and forbids retries.
Use a fresh output directory but never a fresh ledger to reset the allowance.
Reports round time, requests/s, reported tokens/s and latency percentiles;
records every request and error. This measures functional throughput, not
agreement with a rule baseline. Extra CLI arguments override defaults below.
HELP
  exit 0
fi

: "${MODEL:?Set MODEL to the served model identifier}"
: "${REQUESTS_JSONL:?Set REQUESTS_JSONL to actual per-agent request/audit JSONL}"
PYTHON_BIN=${PYTHON_BIN:-python3}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
CAMPAIGN_LEDGER="$PROJECT_DIR/runs/campaign-real-requests.db"
if [[ -n ${BUDGET_LEDGER:-} && $BUDGET_LEDGER != "$CAMPAIGN_LEDGER" ]]; then
  printf 'Research benchmark must use %s; separate ledgers cannot reset the allowance.\n' "$CAMPAIGN_LEDGER" >&2
  exit 2
fi
for argument in "$@"; do
  if [[ $argument == --budget-ledger || $argument == --budget-ledger=* ]]; then
    printf 'The research script fixes --budget-ledger to the shared campaign path.\n' >&2
    exit 2
  fi
done

args=(--requests-jsonl "$REQUESTS_JSONL" --model "$MODEL"
  --base-url "${BASE_URL:-${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}}"
  --num-requests "${NUM_AGENTS:-30}" --rounds "${ROUNDS:-1}"
  --concurrency "${CONCURRENCY:-4}"
  --request-timeout "${REQUEST_TIMEOUT:-120}" --retries "${RETRIES:-0}"
  --max-tokens "${MAX_TOKENS:-1536}" --temperature "${TEMPERATURE:-0}"
  --output "${BENCH_OUTPUT:-$PROJECT_DIR/runs/vllm_benchmark}"
  --budget-ledger "$CAMPAIGN_LEDGER"
  --request-limit "${REQUEST_LIMIT:-40000}")
if [[ -n ${SCHEMA_JSON:-} ]]; then
  args+=(--schema "$SCHEMA_JSON")
fi
if [[ -n ${MODEL_REVISION:-} ]]; then
  args+=(--model-revision "$MODEL_REVISION")
fi
if [[ -n ${SERVER_MANIFEST:-} ]]; then
  args+=(--server-manifest "$SERVER_MANIFEST")
fi
if [[ -n ${CHAT_TEMPLATE_KWARGS_JSON:-} ]]; then
  args+=(--chat-template-kwargs "$CHAT_TEMPLATE_KWARGS_JSON")
fi
exec "$PYTHON_BIN" -m wolfbench.llm.backend "${args[@]}" "$@"
