"""The `./glimmer` command line.

  ./glimmer setup              install everything (see scripts/setup.sh)
  ./glimmer doctor             check this Mac, the install and the models
  ./glimmer app                open the chat playground in your browser
  ./glimmer mac                build and open the native macOS app
  ./glimmer chat               chat in the terminal
  ./glimmer serve              run an OpenAI-compatible API server only
  ./glimmer finetune ...       prepare data, train, test a LoRA adapter
  ./glimmer bench              measure prompt and generation speed
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from . import __version__, engines, paths, system

TTY = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if TTY else text


def bold(t): return _c("1", t)
def dim(t): return _c("2", t)
def green(t): return _c("32", t)
def yellow(t): return _c("33", t)
def red(t): return _c("31", t)


def run(cmd: list, **kw) -> int:
    print(dim("$ " + " ".join(str(c) for c in cmd)), flush=True)
    try:
        return subprocess.call([str(c) for c in cmd], **kw)
    except KeyboardInterrupt:
        return 130


def resolve_profile(name: str | None) -> str:
    if not name or name == "auto":
        return engines.auto_profile()
    if name not in engines.PROFILES:
        sys.exit(f"Unknown engine {name!r}. Choose one of: auto, {', '.join(engines.PROFILES)}")
    return name


def resolve_adapter(adapter: str | None) -> str | None:
    if not adapter:
        return None
    p = Path(adapter)
    if not p.is_absolute():
        p = (Path.cwd() / p) if (Path.cwd() / p).exists() else paths.ROOT / p
    if not (p / "adapters.safetensors").exists():
        sys.exit(f"No LoRA adapter at {adapter} (expected adapters.safetensors inside). "
                 f"Train one with ./glimmer finetune train")
    return paths.rel(p)


def _get_json(url: str, timeout: float = 1.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def _playground(port: int):
    try:
        return _get_json(f"http://127.0.0.1:{port}/api/engine")
    except Exception:
        return None


def _engine_busy_guard(force: bool = False) -> None:
    """Training/benchmarks need the memory a loaded chat engine is holding."""
    try:
        pid = int(engines.PIDFILE.read_text().split()[0])
        os.kill(pid, 0)
    except (OSError, ValueError, IndexError):
        return
    msg = ("A Glimmer engine is still loaded (it holds ~15 GB). Click 'Unload model' in the playground's "
           "engine menu, quit the app, or run ./glimmer stop, then try again.")
    if force:
        print(yellow("! " + msg))
    else:
        sys.exit(msg)


# ------------------------------------------------------------------------------------------ doctor
def cmd_doctor(args) -> int:
    fails = 0

    def line(status: str, label: str, detail: str = ""):
        nonlocal fails
        icon = {"ok": green("✓"), "warn": yellow("!"), "fail": red("✗")}[status]
        fails += status == "fail"
        print(f"  {icon} {label}" + (dim(f"  {detail}") if detail else ""))

    s = system.summary()
    print(bold(f"Glimmer {__version__} · doctor\n"))
    print(bold("This Mac"))
    line("ok" if s["apple_silicon"] else "fail", s["chip"], "" if s["apple_silicon"] else "needs an Apple Silicon Mac")
    major = int((s["macos"] or "0").split(".")[0] or 0)
    line("ok" if major >= 15 else "warn" if major >= 14 else "fail", f"macOS {s['macos']}",
         "" if major >= 15 else "macOS 15 or newer recommended")
    ram = s["ram_gib"]
    line("ok" if ram >= 32 else "warn" if ram >= 24 else "fail", f"{ram:.0f} GB unified memory",
         "comfortable" if ram >= 32 else "works; close big apps while chatting" if ram >= 24 else "the 30B model needs 24 GB or more")
    line("ok", f"GPU memory budget {s['gpu_budget_gib']} GB", "Metal's recommended working set")
    free_disk = shutil.disk_usage(paths.ROOT).free / 2**30
    need = 0 if paths.MLX_DIR.exists() and paths.GGUF_MODEL.exists() else 45
    line("ok" if free_disk >= need + 5 else "fail", f"{free_disk:.0f} GB free disk",
         f"setup needs ~{need} GB" if need else "")
    fp = s.get("free_pct")
    if fp is not None:
        line("ok" if fp >= 25 else "warn", f"{fp}% memory free right now",
             "" if fp >= 25 else "quit large apps before loading the model")

    print(bold("\nSoftware"))
    try:
        import mlx.core as mx
        import mlx_lm
        line("ok", f"MLX {mx.__version__}, mlx-lm {mlx_lm.__version__}")
    except Exception as e:  # pragma: no cover - depends on the install
        line("fail", "MLX not importable", str(e)[:80])
    if paths.LLAMA_SERVER.exists():
        out = subprocess.run([str(paths.LLAMA_SERVER), "--version"], capture_output=True, text=True).stderr
        ver = next((l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("version")), "built")
        line("ok", f"llama.cpp {ver}")
    else:
        line("warn", "llama.cpp not built", "Turbo/Vision/Lean engines need it: scripts/build_llama_cpp.sh")

    print(bold("\nModel files"))
    for label, p in [("GGUF model (llama.cpp)", paths.GGUF_MODEL), ("DFlash-2 drafter (Turbo)", paths.GGUF_DRAFT),
                     ("Vision projector", paths.GGUF_MMPROJ), ("MLX 4-bit model", paths.MLX_DIR / "config.json")]:
        if p.exists():
            size = sum(f.stat().st_size for f in p.parent.glob("*.safetensors")) if p.name == "config.json" else p.stat().st_size
            line("ok", label, f"{size / 2**30:.1f} GB")
        elif p.name == "config.json" and (paths.INT4_DIR / "config.json").exists():
            line("warn", label, "not converted yet: ./glimmer convert")
        else:
            line("warn", label, "missing: ./glimmer download")

    print(bold("\nEngines"))
    rec = engines.auto_profile()
    for p in engines.PROFILES.values():
        ok, why = p.available()
        fit = p.gpu_gib <= s["gpu_budget_gib"] - 1
        tag = " (recommended)" if p.id == rec else ""
        if not ok:
            line("warn", f"{p.title}{tag}", why)
        else:
            line("ok" if fit else "warn", f"{p.title}{tag}",
                 f"{p.decode_tps}, {p.gpu_gib} GB" + ("" if fit else ", tight fit: close other apps"))
    ads = engines.list_adapters()
    if ads:
        print(bold("\nLoRA adapters"))
        for a in ads:
            line("ok", a["name"], a["path"])
    print()
    if fails:
        print(red(f"{fails} problem(s) found."))
    else:
        print(green("Ready.") + f" Start chatting with {bold('./glimmer app')}")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------ models
def cmd_download(args) -> int:
    return run([paths.SCRIPTS / "download_models.sh", args.what])


def cmd_convert(args) -> int:
    return run([paths.PYTHON, paths.SCRIPTS / "convert_int4_to_mlx.py", *args.extra], cwd=paths.ROOT)


# ------------------------------------------------------------------------------------------ serving
def cmd_serve(args) -> int:
    profile = engines.PROFILES[resolve_profile(args.engine)]
    ok, why = profile.available()
    if not ok:
        sys.exit(f"{profile.title} is not installed ({why}). Run ./glimmer setup")
    adapter = resolve_adapter(args.adapter)
    if adapter and not profile.adapters:
        sys.exit("LoRA adapters run on the MLX engine: add --engine mlx")
    if args.host not in ("127.0.0.1", "localhost"):
        print(yellow(f"! Listening on {args.host}: anyone on your network can use this model."))
    try:
        engines.refuse_while_training()
    except RuntimeError as e:
        sys.exit(str(e))
    engines.kill_stale_engine()
    cmd = engines.command(profile, args.port, adapter, ctx=args.ctx, host=args.host)
    print(bold(f"{profile.title}") + f"  ·  OpenAI-compatible API at http://{args.host}:{args.port}/v1")
    print(dim(f"  try: curl http://127.0.0.1:{args.port}/v1/chat/completions -H 'Content-Type: application/json' "
              """-d '{"messages":[{"role":"user","content":"Hello!"}]}'"""))
    print(dim("  Ctrl+C to stop\n"), flush=True)
    return run(cmd, env=engines.engine_env(), cwd=paths.ROOT)


def _exit_with_parent(ppid: int) -> None:
    """Started by Glimmer.app: if the app goes away (even a force quit), shut down and unload the model."""
    while os.getppid() == ppid:
        time.sleep(1)
    os.kill(os.getpid(), signal.SIGTERM)           # uvicorn's graceful shutdown stops the engine


def cmd_app(args) -> int:
    url = f"http://127.0.0.1:{args.port}"
    if _playground(args.port) is not None:
        print(f"Glimmer is already running at {url}")
        if not args.no_open:
            webbrowser.open(url)
        return 0
    if args.engine:
        os.environ["GLIMMER_PROFILE"] = resolve_profile(args.engine)
    if args.adapter:
        os.environ["GLIMMER_ADAPTER"] = resolve_adapter(args.adapter)
        os.environ.setdefault("GLIMMER_PROFILE", "mlx")
    if args.no_engine:
        os.environ["GLIMMER_NO_AUTOSTART"] = "1"
    if os.environ.pop("GLIMMER_PARENT_WATCH", None) == "1":
        threading.Thread(target=_exit_with_parent, args=(os.getppid(),), daemon=True).start()

    def open_when_up():
        for _ in range(100):
            time.sleep(0.2)
            if _playground(args.port) is not None:
                print(f"Glimmer is running at {bold(url)}  (Ctrl+C to quit; the model unloads with it)", flush=True)
                if not args.no_open:
                    webbrowser.open(url)
                return

    threading.Thread(target=open_when_up, daemon=True).start()
    from .playground import server
    server.main(port=args.port)
    return 0


def cmd_mac(args) -> int:
    rc = run(["bash", paths.ROOT / "macos" / "build_app.sh"])
    if rc == 0 and not args.no_open:
        rc = run(["open", paths.ROOT / "macos" / "build" / "Glimmer.app"])
    return rc


def cmd_stop(args) -> int:
    engines.kill_stale_engine()
    pg = _playground(8765)
    print("Stopped any engine Glimmer left running." +
          (" The playground server is still running at http://127.0.0.1:8765 (quit it with Ctrl+C)." if pg else ""))
    return 0


# ------------------------------------------------------------------------------------------ terminal chat
def _stream(port: int, engine_kind: str, messages: list, effort: str, show_thinking: bool) -> str:
    import httpx
    from .channels import ChannelParser
    body = {"messages": messages, "stream": True, "max_tokens": 8192, "reasoning_effort": effort,
            "chat_template_kwargs": {"reasoning_effort": effort}}
    parser = ChannelParser() if engine_kind == "mlx" else None
    answer, thinking_shown, started = [], False, False
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                          timeout=httpx.Timeout(None, connect=10)) as r:
            if r.status_code != 200:
                print(red(f"engine error {r.status_code}: {r.read().decode(errors='ignore')[:300]}"))
                return ""
            print(bold("glimmer › "), end="", flush=True)
            for line in r.iter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                try:
                    obj = json.loads(line[5:])
                except json.JSONDecodeError:
                    continue
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    pieces = []
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if rc:
                        pieces.append(("reasoning", rc))
                    if d.get("content"):
                        pieces += parser.feed(d["content"]) if parser else [("content", d["content"])]
                    for kind, text in pieces:
                        if kind == "reasoning":
                            if show_thinking:
                                print(dim(text), end="", flush=True)
                            elif not thinking_shown:
                                print(dim("thinking…"), end="", flush=True)
                            thinking_shown = True
                        else:
                            if not started:
                                started = True
                                if thinking_shown and not show_thinking:
                                    print("\r\033[K" + bold("glimmer › ") if TTY else "\n", end="")
                                elif thinking_shown:
                                    print("\n")
                            answer.append(text)
                            print(text, end="", flush=True)
            if parser:
                for kind, text in parser.flush():
                    if kind == "content":
                        answer.append(text)
                        print(text, end="", flush=True)
    except KeyboardInterrupt:
        print(dim("  [stopped]"), end="")
    print()
    return "".join(answer)


def cmd_chat(args) -> int:
    effort, mgr = args.effort, None
    pg = _playground(8765)
    if pg and pg.get("status") == "ready" and not args.engine and not args.adapter:
        port, kind = pg["port"], pg["engine"]
        print(dim(f"Using the engine the playground already loaded: {pg['title']}"))
    else:
        profile = resolve_profile(args.engine or ("mlx" if args.adapter else None))
        adapter = resolve_adapter(args.adapter)
        mgr = engines.EngineManager(port=args.port)
        print(dim(f"Loading {engines.PROFILES[profile].title}{' + ' + adapter if adapter else ''}…"), flush=True)
        try:
            mgr.start(profile, adapter)
        except RuntimeError as e:
            sys.exit(str(e))
        if not mgr.wait_ready():
            sys.exit(f"The engine failed to start: {mgr.error}")
        port, kind = mgr.port, engines.PROFILES[profile].engine
    print(dim("Type a message. /reset starts over, /effort low|medium|high|xhigh, /exit quits.\n"))
    history: list[dict] = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    try:
        while True:
            try:
                q = input(bold("you › "))
            except EOFError:
                break
            cmd = q.strip()
            if not cmd:
                continue
            if cmd in ("/exit", "/quit", "/q"):
                break
            if cmd == "/reset":
                history = history[:1] if args.system else []
                print(dim("(new conversation)"))
                continue
            if cmd.startswith("/effort"):
                parts = cmd.split()
                if len(parts) == 2 and parts[1] in ("low", "medium", "high", "xhigh"):
                    effort = parts[1]
                print(dim(f"(thinking effort: {effort})"))
                continue
            history.append({"role": "user", "content": q})
            reply = _stream(port, kind, history, effort, args.show_thinking)
            if reply:
                history.append({"role": "assistant", "content": reply})
            else:
                history.pop()
    except KeyboardInterrupt:
        print()
    finally:
        if mgr:
            mgr.stop()
    return 0


# ------------------------------------------------------------------------------------------ fine-tuning
DEFAULT_CONFIG = paths.FINETUNE / "sft_1k.yaml"


def _train_in_background(cmd: list, name: str) -> int:
    """Long runs: train detached from this terminal, keep the Mac awake until training exits, log to logs/."""
    if engines.training_pid():
        sys.exit(f"Fine-tuning is already running (process {engines.training_pid()}).")
    paths.LOGS.mkdir(exist_ok=True)
    log = paths.LOGS / f"finetune-{name}-{time.strftime('%Y%m%d-%H%M')}.log"
    with open(log, "w") as f:
        f.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        f.flush()
        proc = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                cwd=paths.ROOT, env=engines.engine_env(), start_new_session=True)
    subprocess.Popen(["caffeinate", "-ims", "-w", str(proc.pid)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print(bold(f"Training in the background (process {proc.pid}).") +
          " This Mac stays awake until it finishes: keep it plugged in, with the lid open.")
    print(f"  follow it:  tail -f {paths.rel(log)}")
    print(f"  stop it:    kill {proc.pid}   (the checkpoints saved so far are kept)")
    print(dim("  Chat models can't be loaded while it runs: both need most of this Mac's memory."))
    return 0


def cmd_finetune(args) -> int:
    train = [paths.PYTHON, paths.FINETUNE / "train.py"]
    if args.step == "prepare":
        return run([paths.PYTHON, paths.FINETUNE / "prepare_data.py", *args.extra], cwd=paths.ROOT)
    _engine_busy_guard()
    if args.step == "eval":
        if not args.adapter:
            sys.exit("Which adapter? For example: ./glimmer finetune eval --adapter adapters/sft_1k")
        return run([paths.PYTHON, paths.FINETUNE / "evaluate.py", "--adapter", resolve_adapter(args.adapter), *args.extra],
                   cwd=paths.ROOT, env=engines.engine_env())
    if not (paths.MLX_DIR / "config.json").exists():
        sys.exit("The MLX model is missing: run ./glimmer convert first")
    if args.step in ("train", "smoke"):
        if not (paths.DATA / "sft_1k" / "train.jsonl").exists() and str(args.config) == str(DEFAULT_CONFIG):
            print(yellow("No training data yet; preparing the 1k Dolly sample first."))
            if run([paths.PYTHON, paths.FINETUNE / "prepare_data.py"], cwd=paths.ROOT):
                return 1
        extra = list(args.extra)
        if args.step == "smoke":
            extra = ["--iters", "20", "--steps-per-report", "5", "--steps-per-eval", "20", "--val-batches", "5",
                     "--save-every", "20", "--adapter-path", "adapters/smoke", *extra]
        if args.background:
            return _train_in_background([*train, "-c", args.config, *extra], Path(args.config).stem)
        return run([*train, "-c", args.config, *extra], cwd=paths.ROOT, env=engines.engine_env())
    if args.step == "test":
        import yaml
        cfg = yaml.safe_load(Path(args.config).read_text())
        cfg.update(train=False, test=True)
        if args.base:
            cfg["adapter_path"] = ""                       # mlx-lm tests the plain model when the path is empty
        elif args.adapter:
            cfg["adapter_path"] = resolve_adapter(args.adapter)
        tmp = Path(tempfile.mkstemp(prefix="glimmer-test-", suffix=".yaml")[1])
        tmp.write_text(yaml.safe_dump(cfg))
        try:
            return run([*train, "-c", tmp, *args.extra], cwd=paths.ROOT, env=engines.engine_env())
        finally:
            tmp.unlink(missing_ok=True)
    return 1


# ------------------------------------------------------------------------------------------ benchmark
def cmd_bench(args) -> int:
    _engine_busy_guard()
    if args.engine == "mlx":
        return run([paths.VENV_BIN / "mlx_lm.benchmark", "--model", paths.MLX_DIR,
                    "-p", args.prompt_tokens, "-g", args.gen_tokens, "-n", args.trials], env=engines.engine_env())
    bench = paths.LLAMA_BIN / "llama-bench"
    if not bench.exists():
        sys.exit("llama.cpp is not built: scripts/build_llama_cpp.sh")
    return run([bench, "-m", paths.GGUF_MODEL, "-ngl", "999", "-fa", "1", "-p", args.prompt_tokens,
                "-n", args.gen_tokens, "-r", args.trials], env=engines.engine_env())


# ------------------------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="glimmer", description="Run and fine-tune Muse Glimmer 1.5 locally on Apple Silicon.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n", 2)[2])
    ap.add_argument("--version", action="version", version=f"glimmer {__version__}")
    sub = ap.add_subparsers(dest="cmd", metavar="command")
    eng_help = "auto (default), mlx, turbo, vision or lean"

    p = sub.add_parser("doctor", help="check this Mac, the install and the models")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("download", help="download model files from Hugging Face")
    p.add_argument("what", nargs="?", default="all", choices=["gguf", "int4", "all"])
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("convert", help="convert the official INT4 weights to MLX (exact, ~1 min)")
    p.set_defaults(fn=cmd_convert, passthrough=True)

    p = sub.add_parser("app", help="open the chat playground in your browser")
    p.add_argument("--engine", help=eng_help)
    p.add_argument("--adapter", help="LoRA adapter folder to load (MLX engine)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-open", action="store_true", help="don't open a browser tab")
    p.add_argument("--no-engine", action="store_true", help="start without loading a model")
    p.set_defaults(fn=cmd_app)

    p = sub.add_parser("mac", help="build and open the native macOS app")
    p.add_argument("--no-open", action="store_true")
    p.set_defaults(fn=cmd_mac)

    p = sub.add_parser("chat", help="chat in the terminal")
    p.add_argument("--engine", help=eng_help)
    p.add_argument("--adapter", help="LoRA adapter folder to load (MLX engine)")
    p.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh"], help="thinking effort")
    p.add_argument("--system", help="system prompt")
    p.add_argument("--show-thinking", action="store_true", help="print the model's reasoning")
    p.add_argument("--port", type=int, default=8182)
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser("serve", help="run an OpenAI-compatible API server (no UI)")
    p.add_argument("--engine", help=eng_help)
    p.add_argument("--adapter", help="LoRA adapter folder to load (MLX engine)")
    p.add_argument("--port", type=int, default=8181)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--ctx", type=int, help="context length for llama.cpp engines")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("stop", help="stop an engine left running by a crashed app")
    p.set_defaults(fn=cmd_stop)

    p = sub.add_parser("finetune", help="LoRA fine-tuning: prepare | train | smoke | test | eval",
                       description="prepare: build data/sft_1k from Dolly (or --input yours.jsonl)  ·  "
                                   "train: QLoRA SFT with finetune/sft_1k.yaml (~40 min on an M5 Pro)  ·  "
                                   "smoke: 20 steps to check everything works (~2 min)  ·  "
                                   "test: test-set loss and perplexity of an adapter  ·  "
                                   "eval: base vs fine-tuned replies, scored against the references and by a judge")
    p.add_argument("step", choices=["prepare", "train", "smoke", "test", "eval"])
    p.add_argument("-c", "--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--adapter", help="adapter to evaluate (test, eval)")
    p.add_argument("--base", action="store_true", help="evaluate the model without any adapter (test)")
    p.add_argument("--background", action="store_true",
                   help="train: run detached and keep the Mac awake, logging to logs/ (for runs of many hours)")
    p.set_defaults(fn=cmd_finetune, passthrough=True)   # other flags go to mlx_lm.lora / prepare_data.py

    p = sub.add_parser("bench", help="measure prompt and generation speed")
    p.add_argument("--engine", default="mlx", choices=["mlx", "llama"])
    p.add_argument("-p", "--prompt-tokens", default="512")
    p.add_argument("-g", "--gen-tokens", default="128")
    p.add_argument("-n", "--trials", default="3")
    p.set_defaults(fn=cmd_bench)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args, unknown = ap.parse_known_args(argv)
    if not getattr(args, "fn", None):
        ap.print_help()
        return 0
    if unknown and not getattr(args, "passthrough", False):
        ap.error(f"unrecognized arguments: {' '.join(unknown)}")
    args.extra = [a for a in unknown if a != "--"]
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
