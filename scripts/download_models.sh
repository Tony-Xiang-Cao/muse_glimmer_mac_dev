#!/usr/bin/env bash
# Download the official Muse Glimmer 1.5 quantized artifacts from Hugging Face (Apache-2.0, not gated).
#
#   1. meta-models/Muse-Glimmer-1.5-30B-GGUF  -> llama.cpp inference (QAT INT4 codes stored losslessly as Q4_K,
#                                              + DFlash-2 speculative drafter + vision mmproj)          ~17.9 GiB
#   2. meta-models/Muse-Glimmer-1.5-30B-INT4  -> exact packed QAT INT4 language-model weights, converted to MLX
#                                              for MLX inference and QLoRA fine-tuning (vision shard skipped) ~13.4 GiB
#
# Usage: scripts/download_models.sh [gguf|int4|all]   (default: all)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF="$ROOT/.venv/bin/hf"
export HF_XET_HIGH_PERFORMANCE=1   # parallel xet chunk downloads

what="${1:-all}"

if [[ "$what" == "gguf" || "$what" == "all" ]]; then
  "$HF" download meta-models/Muse-Glimmer-1.5-30B-GGUF \
    --local-dir "$ROOT/models/Muse-Glimmer-1.5-30B-GGUF"
fi

if [[ "$what" == "int4" || "$what" == "all" ]]; then
  # Shards 1-3 hold the language model; shard 4 is the vision encoder (not needed for text fine-tuning).
  # (repeat --include per pattern: hf treats extra positional names as an explicit file list)
  "$HF" download meta-models/Muse-Glimmer-1.5-30B-INT4 \
    --local-dir "$ROOT/models/Muse-Glimmer-1.5-30B-INT4" \
    --include "*.json" --include "*.jinja" --include "*.md" --include "LICENSE" \
    --include "model-0000[1-3]-of-00004.safetensors"
fi
echo "DONE: $what"
