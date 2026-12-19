#!/usr/bin/env bash
# Build llama.cpp with Metal for the Turbo (DFlash-2), Vision and Lean engines.
# Pinned to the commit Glimmer was tested with: it has the muse-glimmer architecture, DFlash-2 speculative
# decoding and Glimmer 1.5 vision. Override with LLAMA_CPP_COMMIT=<sha> to try a newer one.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
COMMIT="${LLAMA_CPP_COMMIT:-e922afc6eaafefa3aafe1ef5a806643171b46841}"
DIR="$ROOT/third_party/llama.cpp"

CMAKE="$(command -v cmake || true)"
[[ -z "$CMAKE" && -x "$ROOT/.venv/bin/cmake" ]] && CMAKE="$ROOT/.venv/bin/cmake"
[[ -n "$CMAKE" ]] || { echo "cmake not found. Install it with:  brew install cmake   (or rerun ./glimmer setup)" >&2; exit 1; }

if [[ ! -d "$DIR/.git" ]]; then
  echo "Cloning llama.cpp…"
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$DIR"
fi
if [[ "$(git -C "$DIR" rev-parse HEAD)" != "$COMMIT"* ]]; then
  git -C "$DIR" fetch --quiet origin "$COMMIT" 2>/dev/null || git -C "$DIR" fetch --quiet origin
  git -C "$DIR" checkout --quiet "$COMMIT"
fi
echo "Building llama.cpp $(git -C "$DIR" rev-parse --short HEAD) with Metal…"
"$CMAKE" -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF >/dev/null
"$CMAKE" --build "$DIR/build" --config Release -j "$(sysctl -n hw.ncpu)" --target llama-server llama-bench
echo "llama.cpp ready: $DIR/build/bin/llama-server"
