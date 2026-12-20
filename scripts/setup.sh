#!/usr/bin/env bash
# One-command install for Glimmer on an Apple Silicon Mac. Safe to re-run: every step skips work that is done.
#
#   ./glimmer setup              everything: MLX + llama.cpp engines and all model files (~31 GB download)
#   ./glimmer setup --mlx        MLX only: chat (Balanced engine) and fine-tuning (~13 GB download)
#   ./glimmer setup --no-models  software only (download the models later with ./glimmer download)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"

MODE=full
MODELS=1
for arg in "$@"; do
  case "$arg" in
    --mlx) MODE=mlx ;;
    --no-models) MODELS=0 ;;
    -h|--help) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg  (see ./glimmer setup --help)" >&2; exit 2 ;;
  esac
done

if [[ -t 1 ]]; then B=$'\033[1m' P=$'\033[1;35m' R=$'\033[31m' X=$'\033[0m'; else B="" P="" R="" X=""; fi
step() { printf '\n%s==>%s %s%s%s\n' "$P" "$X" "$B" "$*" "$X"; }
note() { printf '    %s\n' "$*"; }
die() { printf '\n%s%s%s\n' "$R" "$*" "$X" >&2; exit 1; }
started=$(date +%s)

# Model files (the same names as src/glimmer/paths.py)
G=models/Muse-Glimmer-1.5-30B-GGUF
GGUF_MODEL=$G/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
GGUF_DRAFT=$G/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
GGUF_MMPROJ=$G/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
INT4=models/Muse-Glimmer-1.5-30B-INT4
MLX=models/Muse-Glimmer-1.5-30B-MLX-4bit

# Disk space in GB (rounded up) for the model files this run still has to download or convert; 0 when all are here.
missing_model_gb() {
  local gb=0 n=0 f
  if [[ $MODE == full ]]; then
    [[ -f $GGUF_MODEL ]] || gb=$(( gb + 15 ))
    [[ -f $GGUF_DRAFT ]] || gb=$(( gb + 2 ))
    [[ -f $GGUF_MMPROJ ]] || gb=$(( gb + 2 ))
  fi
  if [[ ! -f $MLX/config.json ]]; then
    for f in "$INT4"/model-0000{1,2,3}-of-00004.safetensors; do
      if [[ -f $f ]]; then n=$(( n + 1 )); fi
    done
    (( n == 3 )) || gb=$(( gb + 14 ))      # Meta's INT4 weights, the input to the conversion
    gb=$(( gb + 14 ))                       # the converted MLX model
  fi
  echo "$gb"
}

# ------------------------------------------------------------------------------------------------ the Mac
step "Checking this Mac"
[[ "$(uname -s)" == Darwin ]] || die "Glimmer runs on macOS."
[[ "$(uname -m)" == arm64 ]] || die "Glimmer needs an Apple Silicon Mac (M1 or newer)."
ram=$(( $(sysctl -n hw.memsize) / 1073741824 ))
note "$(sysctl -n machdep.cpu.brand_string), ${ram} GB memory, macOS $(sw_vers -productVersion)"
if (( ram < 24 )); then
  note "! The 30B model needs 24 GB of memory or more. Setup continues, but the model will not fit in ${ram} GB."
fi
if (( MODELS )); then
  need=$(missing_model_gb)
  free=$(df -g "$ROOT" | awk 'NR==2 {print $4}')
  if (( need == 0 )); then
    note "${free} GB free disk; the model files are already here"
  else
    need=$(( need + 3 ))                     # headroom while files download
    (( free >= need )) || die "Only ${free} GB free on this disk; the model files still to download need about ${need} GB. Free some space and run it again."
    note "${free} GB free disk (the missing model files need ~${need} GB)"
  fi
fi
if ! xcode-select -p >/dev/null 2>&1; then
  xcode-select --install >/dev/null 2>&1 || true
  die "Glimmer needs Apple's Command Line Tools (git, clang, swiftc). A dialog to install them just opened;
when it finishes, run ./glimmer setup again."
fi

# ------------------------------------------------------------------------------------------------ Python
step "Python environment (.venv)"
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    brew install uv
  else
    note "Glimmer uses uv (by Astral) to install Python and its packages. The official installer is:"
    note "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    [[ -t 0 ]] || die "Install uv with that command, then run ./glimmer setup again."
    read -r -p "    Run it now? [Y/n] " answer || answer=n
    [[ "${answer:-y}" =~ ^[Yy] ]] || die "Install uv, then run ./glimmer setup again."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi
[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
uv pip install --quiet --python .venv/bin/python -r requirements.txt
note "$(.venv/bin/python --version), mlx-lm $(.venv/bin/python -c 'import mlx_lm; print(mlx_lm.__version__)')"

# ------------------------------------------------------------------------------------------------ llama.cpp
if [[ $MODE == full ]]; then
  step "llama.cpp with Metal (Turbo, Vision and Lean engines)"
  if [[ -x third_party/llama.cpp/build/bin/llama-server ]]; then
    note "already built"
  else
    command -v cmake >/dev/null 2>&1 || uv pip install --quiet --python .venv/bin/python cmake
    scripts/build_llama_cpp.sh
  fi
fi

# ------------------------------------------------------------------------------------------------ models
if (( MODELS )); then
  step "Model files from Hugging Face (meta-models, Apache-2.0; resumes if interrupted)"
  if [[ $MODE == full ]]; then
    if [[ -f $GGUF_MODEL && -f $GGUF_DRAFT && -f $GGUF_MMPROJ ]]; then
      note "GGUF files present"
    else
      scripts/download_models.sh gguf
    fi
  fi
  if [[ -f $MLX/config.json ]]; then
    note "MLX model present"
  else
    scripts/download_models.sh int4
    step "Converting Meta's INT4 weights to MLX (keeps the exact 4-bit codes, about a minute)"
    .venv/bin/python scripts/convert_int4_to_mlx.py
    note "Tip: $INT4 (13 GB) is only needed to convert again; you can delete it."
  fi
fi

# ------------------------------------------------------------------------------------------------ done
step "Checking everything"
./glimmer doctor || true
secs=$(( $(date +%s) - started ))
took=$( (( secs < 90 )) && echo "${secs} s" || echo "$(( (secs + 30) / 60 )) min" )
printf '\n%sSetup finished in %s.%s Start chatting with:  ./glimmer app\n' "$B" "$took" "$X"
