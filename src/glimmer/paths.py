"""Filesystem layout. Everything heavy lives inside the repo folder (git-ignored)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repo root (this file is src/glimmer/paths.py)
MODELS = ROOT / "models"
GGUF_DIR = MODELS / "Muse-Glimmer-1.5-30B-GGUF"
GGUF_MODEL = GGUF_DIR / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GGUF_DRAFT = GGUF_DIR / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GGUF_MMPROJ = GGUF_DIR / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
INT4_DIR = MODELS / "Muse-Glimmer-1.5-30B-INT4"
MLX_DIR = MODELS / "Muse-Glimmer-1.5-30B-MLX-4bit"

LLAMA_CPP = ROOT / "third_party" / "llama.cpp"
LLAMA_BIN = LLAMA_CPP / "build" / "bin"
LLAMA_SERVER = LLAMA_BIN / "llama-server"
LLAMA_CLI = LLAMA_BIN / "llama-cli"

VENV_BIN = ROOT / ".venv" / "bin"
PYTHON = VENV_BIN / "python"
ADAPTERS = ROOT / "adapters"
DATA = ROOT / "data"
LOGS = ROOT / "logs"
SCRIPTS = ROOT / "scripts"
FINETUNE = ROOT / "finetune"

# Per-user app data (chats), outside the repo so a re-clone keeps your history.
APP_HOME = Path(os.environ.get("GLIMMER_HOME", Path.home() / "Library" / "Application Support" / "Glimmer"))
CHATS = APP_HOME / "chats"


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)
