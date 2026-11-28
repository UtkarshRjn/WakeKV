#!/usr/bin/env bash
# Memory-pressure sweep for WakeKV / FlexiCache.
#
# Varies GPU memory utilization (proxy for KV pool pressure), batch size,
# and context length, and runs the real FlexiCache throughput benchmark.
#
# Modes (FlexiCache shim path — not WakeKVRuntime/TransferManager):
#   fullkv   — dense attention, no FlexiCache
#   stock    — stock FlexiCache unstable-head profile
#   reactive — wakekv.flexicache_shim (zero dense heads, rerank every R)
#
# Default OUT_DIR is Results_pressure_v2 so leftover placeholder
# ("status":"scheduled") JSON from the old stub runner cannot skip cells.
# Resumption only skips files that look like successful benchmark outputs.
#
# Env:
#   MODEL, GPU_FRACTIONS, BATCH_SIZES, CTX_LENS, OUTPUT_LEN, NUM_PROMPTS,
#   WAKEKV_ROOT, FLEXI_ROOT, RERANK_INTERVAL, OUT_DIR
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1090
source "$SCRIPT_DIR/wakekv_gpu_lib.sh"

require_flexicache_checkout "$(cd "$SCRIPT_DIR/../.." && pwd)"

MODEL="${MODEL:-mistralai/Mistral-7B-Instruct-v0.2}"
GPU_FRACTIONS="${GPU_FRACTIONS:-0.125 0.25 0.5 0.75}"
BATCH_SIZES="${BATCH_SIZES:-1 4 8}"
CTX_LENS="${CTX_LENS:-8192 16384}"
OUTPUT_LEN="${OUTPUT_LEN:-128}"
NUM_PROMPTS="${NUM_PROMPTS:-8}"
RERANK_INTERVAL="${RERANK_INTERVAL:-1}"
OUT_DIR="${OUT_DIR:-$FLEXI_ROOT/benchmarks/FlexiCache/Throughput/Results_pressure_v2}"

source "$(detect_conda_sh)"
conda activate "${CONDA_ENV:-FlexiCache}"
export PYTHONPATH="$WAKEKV_ROOT:${PYTHONPATH:-}"
export VLLM_USE_V1=1
export VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1
export TORCH_CUDA_ARCH_LIST="$(detect_cuda_arch)"
export VLLM_ENABLE_V1_MULTIPROCESSING=0

BENCH_DIR="$FLEXI_ROOT/benchmarks/FlexiCache/Throughput"
BENCH="$FLEXI_ROOT/benchmarks/benchmark_throughput.py"
DATASET="$BENCH_DIR/Prompts/prompts-Mistral-7B-Instruct-v0.2.json"
mkdir -p "$OUT_DIR"
cd "$BENCH_DIR"

echo "=== $(date) pressure sweep model=$MODEL host=$(hostname) ===" | tee -a "$OUT_DIR/sweep.log"
nvidia-smi -L 2>/dev/null | tee -a "$OUT_DIR/sweep.log" || true

is_successful_benchmark() {
  # Skip only validated successful outputs — not placeholders or failures.
  local path="$1"
  python - "$path" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file() or p.stat().st_size == 0:
    sys.exit(1)
try:
    data = json.loads(p.read_text())
except Exception:
    sys.exit(1)
if not isinstance(data, dict):
    sys.exit(1)
status = data.get("status")
sweep = data.get("sweep") if isinstance(data.get("sweep"), dict) else {}
if status in ("scheduled", "failed") or sweep.get("status") in ("scheduled", "failed"):
    sys.exit(1)
if sweep.get("status") == "ok" or status == "ok":
    sys.exit(0)
# Real FlexiCache / vLLM throughput JSON markers.
keys = (
    "tokens_per_second", "requests_per_second", "elapsed_time",
    "metrics", "throughput", "total_token_throughput",
)
sys.exit(0 if any(k in data for k in keys) else 1)
PY
}

run_cell() {
  local label="$1" mode="$2" frac="$3" bs="$4" ctx="$5"
  local outfile="$OUT_DIR/${label}.json"
  if is_successful_benchmark "$outfile"; then
    echo ">>> SKIP (done): $outfile" | tee -a "$OUT_DIR/sweep.log"
    return 0
  fi
  if [ -s "$outfile" ]; then
    echo ">>> RE-RUN (stale/failed placeholder): $outfile" | tee -a "$OUT_DIR/sweep.log"
    rm -f "$outfile"
  fi
  # Leave headroom for weights: util ≈ fraction of remaining after a floor.
  local gpu_util
  gpu_util="$(python - <<PY
frac=float("$frac")
# Map pool fraction into vLLM gpu-memory-utilization; keep a small floor so
# the engine can load weights under tight pressure cells.
print(f"{max(0.20, min(0.95, 0.20 + 0.75 * frac)):.4f}")
PY
)"
  local max_model_len=$(( ctx + OUTPUT_LEN + 64 ))
  local max_batched="$ctx"
  if [ "$max_batched" -gt 8192 ]; then
    max_batched=8192
  fi
  echo ">>> $(date) $label mode=$mode util=$gpu_util bs=$bs ctx=$ctx" | tee -a "$OUT_DIR/sweep.log"

  local common=(
    --dataset-name leval --dataset-path "$DATASET"
    --model "$MODEL"
    --gpu-memory-utilization "$gpu_util" --tensor-parallel-size 1
    --max-model-len "$max_model_len"
    --no-enable-prefix-caching --disable-cascade-attn
    --max-num-batched-tokens "$max_batched" --max-num-seqs "$bs"
    --input-len "$ctx" --output-len "$OUTPUT_LEN" --num-prompts "$NUM_PROMPTS"
    --random-range-ratio-input 0.3333 --random-range-ratio-output 1
    --seed 42 --output-json "$outfile"
  )

  local status=0
  case "$mode" in
    fullkv)
      python "$BENCH" "${common[@]}" || status=$?
      ;;
    stock)
      python "$BENCH" "${common[@]}" \
        --rerank-frequency 16 --topK-budget 64 --num-unstable-heads 64 \
        --unstable_heads_profile_task gov_report --enable-flexicache \
        || status=$?
      ;;
    reactive)
      python "$SCRIPT_DIR/run_wakekv.py" --mode reactive --rerank-interval "$RERANK_INTERVAL" -- \
        python "$BENCH" "${common[@]}" \
        --rerank-frequency "$RERANK_INTERVAL" --topK-budget 64 --num-unstable-heads 64 \
        --unstable_heads_profile_task gov_report --enable-flexicache \
        || status=$?
      ;;
    *)
      echo "unknown mode $mode" >&2
      return 1
      ;;
  esac

  if [ "$status" -ne 0 ] || [ ! -s "$outfile" ]; then
    echo "!!! FAILED $label (exit=$status)" | tee -a "$OUT_DIR/sweep.log"
    python - <<PY
import json, time
from pathlib import Path
out = Path("$outfile")
# Record the failure without inventing throughput numbers.
payload = {
    "label": "$label",
    "model": "$MODEL",
    "gpu_fraction": float("$frac"),
    "gpu_memory_utilization": float("$gpu_util"),
    "batch_size": int("$bs"),
    "ctx": int("$ctx"),
    "output_len": int("$OUTPUT_LEN"),
    "num_prompts": int("$NUM_PROMPTS"),
    "mode": "$mode",
    "status": "failed",
    "exit_code": int("$status"),
    "ts": time.time(),
}
out.write_text(json.dumps(payload, indent=2) + "\n")
print("wrote failure record", out)
PY
  else
    # Annotate the real benchmark JSON with sweep metadata.
    python - <<PY
import json
from pathlib import Path
out = Path("$outfile")
data = json.loads(out.read_text())
if not isinstance(data, dict):
    data = {"benchmark": data}
data.setdefault("sweep", {})
data["sweep"].update({
    "label": "$label",
    "gpu_fraction": float("$frac"),
    "gpu_memory_utilization": float("$gpu_util"),
    "batch_size": int("$bs"),
    "ctx": int("$ctx"),
    "mode": "$mode",
    "status": "ok",
})
out.write_text(json.dumps(data, indent=2) + "\n")
print("annotated", out)
PY
  fi
}

for frac in $GPU_FRACTIONS; do
  for bs in $BATCH_SIZES; do
    for ctx in $CTX_LENS; do
      for mode in fullkv stock reactive; do
        label="f${frac}_b${bs}_c${ctx}_${mode}"
        run_cell "$label" "$mode" "$frac" "$bs" "$ctx"
      done
    done
  done
done

echo "=== $(date) pressure sweep done ===" | tee -a "$OUT_DIR/sweep.log"
ls -l "$OUT_DIR" | tee -a "$OUT_DIR/sweep.log"
