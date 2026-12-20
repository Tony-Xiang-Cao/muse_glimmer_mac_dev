"""Inference engine profiles (tuned on an M5 Pro / 24 GB) and child-process management.

Every profile starts an OpenAI-compatible HTTP server on 127.0.0.1:
  mlx    -> mlx_lm.server on the exact-QAT MLX 4-bit model (supports LoRA adapters)
  turbo  -> llama-server + DFlash-2 speculative drafter (fastest replies, needs the most memory)
  vision -> llama-server + vision projector (image input)
  lean   -> llama-server alone (smallest llama.cpp footprint)
"""
from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import paths, system


@dataclasses.dataclass(frozen=True)
class Profile:
    id: str
    title: str
    engine: str          # "mlx" | "llama"
    summary: str
    gpu_gib: float       # GPU-resident memory measured on an M5 Pro (16K-32K context)
    decode_tps: str      # measured on M5 Pro 24 GB, for the picker
    ctx: int
    vision: bool = False
    dflash: bool = False
    adapters: bool = False

    def available(self) -> tuple[bool, str]:
        need = [paths.MLX_DIR / "config.json"] if self.engine == "mlx" else [paths.LLAMA_SERVER, paths.GGUF_MODEL]
        if self.dflash:
            need.append(paths.GGUF_DRAFT)
        if self.vision:
            need.append(paths.GGUF_MMPROJ)
        missing = [paths.rel(p) for p in need if not Path(p).exists()]
        return (not missing, "missing " + ", ".join(missing) if missing else "")


PROFILES: dict[str, Profile] = {p.id: p for p in [
    Profile("mlx", "Balanced · MLX", "mlx",
            "Steady speed with the least memory. Runs your fine-tuned LoRA adapters.",
            gpu_gib=14.4, decode_tps="~18 tok/s", ctx=32768, adapters=True),
    Profile("turbo", "Turbo · DFlash-2", "llama",
            "Speculative decoding with Meta's drafter: ~1.5x faster replies. Close big apps on 24 GB Macs.",
            gpu_gib=17.8, decode_tps="~24 tok/s", ctx=16384, dflash=True),
    Profile("vision", "Vision · llama.cpp", "llama",
            "Adds the image encoder so you can attach pictures and screenshots.",
            gpu_gib=16.4, decode_tps="~16 tok/s", ctx=16384, vision=True),
    Profile("lean", "Lean · llama.cpp", "llama",
            "llama.cpp without the drafter, for when other apps need memory.",
            gpu_gib=15.2, decode_tps="~16 tok/s", ctx=32768),
]}

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # Meta's recommended settings


def auto_profile() -> str:
    """Pick the fastest profile that comfortably fits this Mac."""
    budget = system.gpu_budget_gib()
    if budget >= PROFILES["turbo"].gpu_gib + 3 and PROFILES["turbo"].available()[0]:
        return "turbo"
    if PROFILES["mlx"].available()[0]:
        return "mlx"
    for pid in ("lean", "turbo"):
        if PROFILES[pid].available()[0]:
            return pid
    return "mlx"


def list_adapters() -> list[dict]:
    out = []
    if paths.ADAPTERS.exists():
        for d in sorted(paths.ADAPTERS.iterdir()):
            if (d / "adapters.safetensors").exists() and (d / "adapter_config.json").exists():
                out.append({"name": d.name, "path": paths.rel(d),
                            "updated": int((d / "adapters.safetensors").stat().st_mtime)})
    return out


def command(profile: Profile, port: int, adapter: str | None = None, ctx: int | None = None,
            host: str = "127.0.0.1") -> list[str]:
    ctx = ctx or profile.ctx
    if profile.engine == "mlx":
        cmd = [str(paths.VENV_BIN / "mlx_lm.server"), "--model", str(paths.MLX_DIR),
               "--host", host, "--port", str(port),
               "--temp", str(SAMPLING["temperature"]), "--top-p", str(SAMPLING["top_p"]),
               "--top-k", str(SAMPLING["top_k"]), "--max-tokens", "8192",
               "--prompt-cache-size", "4", "--prompt-cache-bytes", str(2 * 2**30)]
        if adapter:
            cmd += ["--adapter-path", str(Path(adapter) if Path(adapter).is_absolute() else paths.ROOT / adapter)]
        return cmd
    cmd = [str(paths.LLAMA_SERVER), "-m", str(paths.GGUF_MODEL),
           "-ngl", "999", "-fa", "on", "-c", str(ctx), "-np", "1", "--jinja",
           "--cache-ram", "1024",                  # host-RAM prompt cache (default 8 GiB is too much here)
           "--host", host, "--port", str(port), "--no-webui",
           "--temp", str(SAMPLING["temperature"]), "--top-p", str(SAMPLING["top_p"]),
           "--top-k", str(SAMPLING["top_k"])]
    if profile.dflash:
        # A verify batch of 8 costs ~100 ms on an M5 Pro vs 164 ms for 16: 7 drafts is the sweet spot.
        cmd += ["-md", str(paths.GGUF_DRAFT), "--spec-type", "draft-dflash", "--spec-draft-n-max", "7", "-ngld", "999"]
    if profile.vision:
        cmd += ["--mmproj", str(paths.GGUF_MMPROJ), "--image-max-tokens", "2048"]
    return cmd


PIDFILE = paths.APP_HOME / "engine.pid"
TRAIN_PIDFILE = paths.APP_HOME / "train.pid"         # written by finetune/train.py while it runs


def training_pid() -> int | None:
    """The process id of a fine-tuning run in progress, if there is one."""
    try:
        pid = int(TRAIN_PIDFILE.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    return pid if "train.py" in cmd else None


def refuse_while_training() -> None:
    """Fine-tuning and a chat engine each need most of a 24 GB Mac's memory; both at once can freeze or restart it."""
    pid = training_pid()
    if pid:
        raise RuntimeError(f"Fine-tuning is running (process {pid}) and is using most of this Mac's memory, so no "
                           f"model can be loaded until it finishes. To stop it early: kill {pid} "
                           "(the checkpoints saved so far are kept).")


def engine_env() -> dict:
    """Environment for engine processes.

    macOS drops Metal residency ~2 s after the GPU goes idle; on a busy 24 GB Mac the 14 GB of weights
    then get compressed, and the next message waits 10-30 s while they page back in. MLX can re-request
    residency on a timer (ml-explore/mlx#4633); llama.cpp keeps residency for 3 min by default.
    """
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
    env.setdefault("GGML_METAL_RESIDENCY_KEEP_ALIVE_S", "1800")
    return env


def kill_stale_engine() -> None:
    """Stop an engine left behind by a crashed Glimmer server (it would hold ~15 GB of GPU memory)."""
    try:
        pid = int(PIDFILE.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return
    cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    if ("mlx_lm.server" in cmd or "llama-server" in cmd) and str(paths.ROOT) in cmd:
        try:
            os.killpg(pid, signal.SIGTERM)      # engines lead their own process group
            for _ in range(40):
                os.kill(pid, 0)
                time.sleep(0.25)
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    PIDFILE.unlink(missing_ok=True)


def _get(url: str, timeout: float = 2.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def warmup(port: int, timeout: float = 600) -> None:
    """One-token request: forces lazy weight loading and Metal kernel compilation."""
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                       "chat_template_kwargs": {"reasoning_effort": "low"}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=timeout).read()


class EngineManager:
    """Runs at most one engine (they each need most of a 24 GB Mac's memory)."""

    def __init__(self, port: int = 8181):
        self.port = port
        self.proc: subprocess.Popen | None = None
        self.profile: Profile | None = None
        self.adapter: str | None = None
        self.status = "stopped"      # stopped | starting | ready | error
        self.error = ""
        self.started_at = 0.0
        self.ready_at = 0.0
        self.log_path: Path | None = None
        self._lock = threading.RLock()
        self._gen = 0

    # -- lifecycle -------------------------------------------------------------------------
    def start(self, profile_id: str, adapter: str | None = None) -> None:
        profile = PROFILES[profile_id]
        ok, why = profile.available()
        if not ok:
            raise RuntimeError(f"{profile.title} is not installed ({why}). Run ./glimmer setup")
        if adapter and not profile.adapters:
            raise RuntimeError(f"{profile.title} cannot load LoRA adapters; use the MLX profile")
        refuse_while_training()
        with self._lock:
            self.stop()
            kill_stale_engine()
            self._gen += 1
            gen = self._gen
            paths.LOGS.mkdir(exist_ok=True)
            self.log_path = paths.LOGS / f"engine-{profile.id}.log"
            log = open(self.log_path, "w")
            env = engine_env()
            self.proc = subprocess.Popen(command(profile, self.port, adapter), stdout=log, stderr=subprocess.STDOUT,
                                         cwd=paths.ROOT, env=env, start_new_session=True)
            paths.APP_HOME.mkdir(parents=True, exist_ok=True)
            PIDFILE.write_text(str(self.proc.pid))
            self.profile, self.adapter = profile, adapter
            self.status, self.error = "starting", ""
            self.started_at, self.ready_at = time.time(), 0.0
        threading.Thread(target=self._wait_ready, args=(gen,), daemon=True).start()

    def _wait_ready(self, gen: int) -> None:
        deadline = time.time() + 900
        while time.time() < deadline:
            with self._lock:
                if gen != self._gen or self.proc is None:
                    return
                if self.proc.poll() is not None:
                    self.status, self.error = "error", f"engine exited (code {self.proc.returncode}); {self.tail()}"
                    return
            try:
                status, _ = _get(f"http://127.0.0.1:{self.port}/health")
                if status == 200:
                    warmup(self.port)
                    with self._lock:
                        if gen == self._gen:
                            self.status, self.ready_at = "ready", time.time()
                    return
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(0.7)
        with self._lock:
            if gen == self._gen:
                self.status, self.error = "error", "engine did not become ready in 15 minutes"

    def stop(self) -> None:
        with self._lock:
            self._gen += 1
            p, self.proc = self.proc, None
            self.status = "stopped"
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=5)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
        if p:
            PIDFILE.unlink(missing_ok=True)

    def wait_ready(self, timeout: float = 900) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.status == "ready":
                return True
            if self.status in ("error", "stopped"):
                return False
            time.sleep(0.5)
        return False

    # -- info ------------------------------------------------------------------------------
    def tail(self, n: int = 12) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        lines = self.log_path.read_text(errors="ignore").splitlines()
        return "\n".join(lines[-n:])

    def info(self) -> dict:
        p = self.profile
        return {"status": self.status, "error": self.error, "port": self.port,
                "profile": p.id if p else None, "title": p.title if p else None,
                "engine": p.engine if p else None, "vision": bool(p and p.vision),
                "adapter": self.adapter, "dflash": bool(p and p.dflash),
                "load_seconds": round(self.ready_at - self.started_at, 1) if self.ready_at else None,
                "since": round(time.time() - self.started_at, 1) if self.status == "starting" else None,
                "pid": self.proc.pid if self.proc else None,
                "log": paths.rel(self.log_path) if self.log_path else None}
