#!/usr/bin/env bash
# Launch one OpenAI-compatible endpoint. TP shards a replica; DP creates
# independent replicas. The required single-node GPU count is TP * DP.
# https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/
# https://docs.vllm.ai/en/stable/features/structured_outputs/
# https://docs.vllm.ai/en/stable/usage/reproducibility/
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  cat <<'HELP'
Usage: MODEL=/path/or/hf-model bash scripts/serve_vllm.sh [extra vllm serve args]

Environment:
  MODEL                     Local safetensors directory (hashed) or remote Hugging Face id
  MODEL_REVISION            Immutable weight commit (required for a manifest)
  TOKENIZER_REVISION        Defaults to MODEL_REVISION when given
  SERVED_MODEL             API model identifier (defaults to MODEL)
  TP=1 DP=1                 Tensor/data parallel sizes; requires TP*DP GPUs
  CUDA_VISIBLE_DEVICES      Standard vLLM device selection, passed through
  HOST=127.0.0.1 PORT=8000   Serving endpoint
  MAX_MODEL_LEN=8192        Prompt plus output budget
  MAX_NUM_SEQS=256          Active sequences per DP rank, not population size
  MAX_NUM_BATCHED_TOKENS    Optional prefill/decode token budget; benchmark before tuning
  GPU_MEMORY_UTILIZATION=.9 DTYPE=auto SERVER_SEED=0
  PREFIX_CACHING=1 CHUNKED_PREFILL=1
  VLLM_BATCH_INVARIANT=1    Scheduling invariance (supported models/hardware only)
  STRUCTURED_OUTPUT_BACKEND=xgrammar
  SERVER_MANIFEST           New JSON provenance path, required for study runs
  PYTHON_BIN=python3 VLLM_BIN=vllm

Use the pinned GPU environment. Pass secrets via environment variables only.
Study manifests use only the settings above. Extra CLI arguments are for
non-study launches only; do not duplicate the managed flags.
HELP
  exit 0
fi

: "${MODEL:?Set MODEL to the model path or Hugging Face model id}"
PYTHON_BIN=${PYTHON_BIN:-python3}
VLLM_BIN=${VLLM_BIN:-vllm}
TP=${TP:-1}
DP=${DP:-1}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
SERVED_MODEL=${SERVED_MODEL:-$MODEL}
if [[ -n ${SERVER_MANIFEST:-} && -d "$MODEL" ]]; then
  MODEL="$(cd "$MODEL" && pwd -P)"
fi
export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-1}

if [[ -n ${SERVER_MANIFEST:-} && $# -ne 0 ]]; then
  printf 'Study launches require managed settings only; no extra vLLM flags.\n' >&2
  exit 2
fi

if ! command -v "$VLLM_BIN" >/dev/null; then
  printf 'vLLM executable not found: %s\n' "$VLLM_BIN" >&2
  exit 1
fi
for parallel in "$TP" "$DP"; do
  if [[ ! $parallel =~ ^[1-9][0-9]*$ ]]; then
    printf 'TP and DP must be positive integers.\n' >&2
    exit 1
  fi
done

cmd=("$VLLM_BIN" serve "$MODEL"
  --served-model-name "$SERVED_MODEL"
  --host "$HOST" --port "$PORT"
  --tensor-parallel-size "$TP" --data-parallel-size "$DP"
  --max-model-len "${MAX_MODEL_LEN:-8192}"
  --max-num-seqs "${MAX_NUM_SEQS:-256}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}"
  --dtype "${DTYPE:-auto}" --seed "${SERVER_SEED:-0}"
  --generation-config vllm
  --enable-request-id-headers
  --structured-outputs-config.backend "${STRUCTURED_OUTPUT_BACKEND:-xgrammar}")

if [[ -n ${MAX_NUM_BATCHED_TOKENS:-} ]]; then
  if [[ ! $MAX_NUM_BATCHED_TOKENS =~ ^[1-9][0-9]*$ ]]; then
    printf 'MAX_NUM_BATCHED_TOKENS must be a positive integer.\n' >&2
    exit 1
  fi
  cmd+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

if [[ -n ${MODEL_REVISION:-} ]]; then
  cmd+=(--revision "$MODEL_REVISION" --tokenizer-revision "${TOKENIZER_REVISION:-$MODEL_REVISION}")
elif [[ -n ${TOKENIZER_REVISION:-} ]]; then
  cmd+=(--tokenizer-revision "$TOKENIZER_REVISION")
fi
if [[ ${PREFIX_CACHING:-1} == 1 ]]; then
  cmd+=(--enable-prefix-caching)
else
  cmd+=(--disable-prefix-caching)
fi
if [[ ${CHUNKED_PREFILL:-1} == 1 ]]; then
  cmd+=(--enable-chunked-prefill)
else
  cmd+=(--disable-chunked-prefill)
fi
for toggle in "$VLLM_BATCH_INVARIANT" "${PREFIX_CACHING:-1}" "${CHUNKED_PREFILL:-1}"; do
  if [[ $toggle != 0 && $toggle != 1 ]]; then
    printf 'Boolean switches must be 0 or 1.\n' >&2
    exit 2
  fi
done
for argument in "$@"; do
  flag=${argument%%=*}
  case "${flag//_/-}" in
    --api-key|--hf-token|--ssl-keyfile-password|--config|--model|--revision|--tokenizer|--tokenizer-revision|--served-model-name|--generation-config|--host|--port|--max-model-len|--seed|--dtype|--tensor-parallel-size|--data-parallel-size|-tp|-dp)
      printf 'Use the configured environment for managed flags and credentials.\n' >&2
      exit 2
      ;;
  esac
done
cmd+=("$@")

# Read version from the same Python environment in which vLLM was installed.
# Save exact argv without secrets. API authentication uses VLLM_API_KEY directly.
WOLFBENCH_SRC="$(cd "$(dirname "$0")/../src" && pwd)" "$PYTHON_BIN" - "${SERVER_MANIFEST:-}" "${cmd[@]}" <<'PY'
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
from datetime import datetime, timezone

version = importlib.metadata.version("vllm")
match = re.match(r"(\d+)\.(\d+)", version)
if not match or tuple(map(int, match.groups())) < (0, 12):
    raise SystemExit(f"vLLM >=0.12 required for structured_outputs; installed {version}")
argv = sys.argv[2:]
if sys.argv[1]:
    if not argv[2].strip() or argv[2].startswith("-"):
        raise SystemExit("Study launch requires a model path or identifier")
    for flag in ("--revision", "--tokenizer-revision"):
        if flag not in argv or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", argv[argv.index(flag)+1]):
            raise SystemExit("Study manifests require immutable model and tokenizer revisions")
    if Path(shutil.which(argv[0])).resolve().parent != Path(sys.executable).absolute().parent:
        raise SystemExit("VLLM_BIN and PYTHON_BIN must use the same environment")
manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "vllm_version": version, "python": platform.python_version(),
    "format": "wolfbench_vllm_1", "argv": argv,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT"),
    "host_platform": platform.platform(),
    "weight_revision": os.environ.get("MODEL_REVISION"),
    "tokenizer_revision": os.environ.get("TOKENIZER_REVISION") or os.environ.get("MODEL_REVISION"),
    "note": "Archive GPU/driver inventory and model/tokenizer contents with the experiment."
}
if sys.argv[1]:
    model = Path(argv[2])
    if model.is_dir():
        sys.path.insert(0, os.environ["WOLFBENCH_SRC"])
        from wolfbench.society.model_files import local_snapshot
        manifest["local_snapshot"] = local_snapshot(argv[2])
    elif model.is_absolute() or argv[2].startswith("."):
        raise SystemExit("Local model directory is unavailable")
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(manifest, ensure_ascii=False), file=sys.stderr)
PY

exec "${cmd[@]}"
