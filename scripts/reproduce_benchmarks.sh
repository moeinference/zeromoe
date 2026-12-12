#!/usr/bin/env bash
# Reproducible ZeroMoE v1.0.0 Quality (WikiText-2 >=100K tokens), Parity, and Competitor Benchmark Suite.
# Usage:
#   ./scripts/reproduce_benchmarks.sh cuda [OUT_DIR]   # NVIDIA 24 GB GPU (L4 / RTX 3090 / 4090)
#   ./scripts/reproduce_benchmarks.sh metal [OUT_DIR]  # Apple Silicon 24 GB+ Mac (M3/M4/M5)
set -euo pipefail

MODE="${1:-auto}"
OUT_DIR="${2:-benchmarks/v100}"
mkdir -p "${OUT_DIR}"

export PYTHONPATH="$(pwd)"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [[ "${MODE}" == "auto" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    MODE="metal"
  else
    MODE="cuda"
  fi
fi

echo "[ZeroMoE v1.0.0] Reproducing ${MODE} verification suite -> ${OUT_DIR}"

if [[ "${MODE}" == "cuda" ]]; then
  # 1. Ensure pre-calibrated Qwen3.6-35B-A3B .zmoe slab is downloaded or built locally
  QWEN36_SLAB="$(python3 -c 'from zeromoe.model_hub import ensure_model_ready; print(ensure_model_ready("qwen3.6-35b"))')"

  # 2. WikiText-2 (131K tokens, seq_len=1024) across Profiles L / N / M / S + 128-tok parity + 5 agentic suites
  python3 -u benchmarks/eval_v100_quality_and_speed.py "${QWEN36_SLAB}" --out-dir "${OUT_DIR}" --ppl-tokens 131072

  # 3. Optional head-to-head competitors if installed (vLLM / llama-server)
  if python3 -c "import vllm" >/dev/null 2>&1; then
    python3 -u benchmarks/eval_v100_competitors.py \
      --engine vllm \
      --model allenai/OLMoE-1B-7B-0125-Instruct \
      --max-model-len 4096 \
      --json-out "${OUT_DIR}/l4_olmoe_vllm.json"
  fi
  if [[ -n "${LLAMA_SERVER_URL:-}" ]]; then
    python3 -u benchmarks/eval_v100_competitors.py \
      --engine endpoint \
      --endpoint "${LLAMA_SERVER_URL}" \
      --model "ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M" \
      --json-out "${OUT_DIR}/l4_qwen36_llamacpp.json"
  fi

elif [[ "${MODE}" == "metal" ]]; then
  # 1. Ensure pre-calibrated OLMoE-1B-7B .zmoe slab is ready
  OLMOE_SLAB="$(python3 -c 'from zeromoe.model_hub import ensure_model_ready; print(ensure_model_ready("olmoe"))')"

  # 2. Run ZeroMoE quality + parity + 5 suites on Apple Metal
  python3 -u benchmarks/eval_v100_quality_and_speed.py "${OLMOE_SLAB}" --out-dir "${OUT_DIR}" --ppl-tokens 102400

  # 3. Optional head-to-head competitors on the identical host (mlx-lm / llama-server)
  if python3 -c "import mlx_lm" >/dev/null 2>&1; then
    python3 -u benchmarks/eval_v100_competitors.py \
      --engine mlx-lm \
      --model mlx-community/OLMoE-1B-7B-0125-Instruct-4bit \
      --json-out "${OUT_DIR}/m5_olmoe_mlx_lm.json"
  fi
  if [[ -n "${LLAMA_SERVER_URL:-}" ]]; then
    python3 -u benchmarks/eval_v100_competitors.py \
      --engine endpoint \
      --endpoint "${LLAMA_SERVER_URL}" \
      --model "allenai/OLMoE-1B-7B-0125-Instruct-GGUF:Q4_K_M" \
      --json-out "${OUT_DIR}/m5_olmoe_llamacpp.json"
  fi
else
  echo "Unknown mode '${MODE}'. Expected 'cuda' or 'metal'." >&2
  exit 1
fi

echo "[ZeroMoE v1.0.0] Done. Artifacts written to ${OUT_DIR}"
