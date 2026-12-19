"""Glimmer Playground backend: a local chat app for Muse Glimmer 1.5.

- serves the web UI (src/glimmer/playground/web)
- runs one inference engine at a time (MLX or llama.cpp) via glimmer.engines.EngineManager
- streams normalized events to the browser: reasoning / content / stats / error / done
- keeps chats as JSON files in ~/Library/Application Support/Glimmer/chats

Everything listens on 127.0.0.1 only.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__, engines, nerdstats, paths, system
from ..channels import ChannelParser

WEB = Path(__file__).resolve().parent / "web"
SETTINGS_FILE = paths.APP_HOME / "settings.json"
EFFORTS = ("low", "medium", "high", "xhigh")
LIVE: dict = {"active": False}          # the reply being generated right now, for the stats panel

manager = engines.EngineManager(port=int(os.environ.get("GLIMMER_ENGINE_PORT", "8181")))


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text())
    except Exception:
        return {}


def save_settings(**kv) -> None:
    s = load_settings()
    s.update(kv)
    paths.APP_HOME.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(s, indent=2))


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    paths.CHATS.mkdir(parents=True, exist_ok=True)
    if os.environ.get("GLIMMER_NO_AUTOSTART") != "1":
        s = load_settings()
        profile = os.environ.get("GLIMMER_PROFILE") or s.get("profile") or engines.auto_profile()
        if profile not in engines.PROFILES or not engines.PROFILES[profile].available()[0]:
            profile = engines.auto_profile()
        adapter = (os.environ.get("GLIMMER_ADAPTER") or s.get("adapter")) if engines.PROFILES[profile].adapters else None
        if adapter and not any(a["path"] == adapter for a in engines.list_adapters()):
            adapter = None
        try:
            manager.start(profile, adapter)
        except Exception as e:  # shown in the UI; the user can pick another engine
            manager.status, manager.error = "error", str(e)
    yield
    manager.stop()


app = FastAPI(title="Glimmer Playground", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.middleware("http")
async def no_stale_assets(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/mini")
def mini():
    """The floating memory monitor."""
    return FileResponse(WEB / "mini.html", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------------- state
@app.get("/api/state")
def state():
    return {
        "version": __version__,
        "engine": manager.info(),
        "profiles": [{**{k: getattr(p, k) for k in ("id", "title", "engine", "summary", "gpu_gib",
                                                     "decode_tps", "ctx", "vision", "dflash", "adapters")},
                      "available": p.available()[0], "missing": p.available()[1]}
                     for p in engines.PROFILES.values()],
        "recommended": engines.auto_profile(),
        "adapters": engines.list_adapters(),
        "system": system.summary(),
        "api_base": f"http://127.0.0.1:{manager.port}/v1",
    }


@app.get("/api/memory")
def memory(details: int = 0):
    out = system.memory()
    if details:
        out["top_apps"] = system.top_memory_apps()
    return out


@app.get("/api/stats")
def stats():
    """Live hardware and generation stats for the "Stats for nerds" panel (cheap: no subprocesses)."""
    info = manager.info()
    loaded = info.get("status") in ("ready", "starting")
    out = nerdstats.snapshot(info.get("pid") if loaded else None)
    prof = engines.PROFILES.get(info.get("profile") or "")
    out["engine"] = {k: info.get(k) for k in ("status", "title", "engine", "pid", "port", "adapter", "load_seconds")}
    out["engine"]["ctx"] = prof.ctx if prof and loaded else None
    gen = {k: v for k, v in LIVE.items() if k != "t0" and k != "first"}
    if LIVE.get("active"):
        now = time.time()
        n = LIVE["reasoning"] + LIVE["content"]
        gen.update(tokens=n, elapsed_s=round(now - LIVE["t0"], 1))
        if LIVE.get("first"):
            gen["ttft_s"] = round(LIVE["first"] - LIVE["t0"], 2)
            if n > 1 and now > LIVE["first"]:
                gen["tps"] = round((n - 1) / (now - LIVE["first"]), 1)
    out["gen"] = gen
    return out


@app.get("/api/engine")
def engine_info():
    return manager.info()


@app.post("/api/engine")
async def switch_engine(req: Request):
    body = await req.json()
    profile = body.get("profile")
    if profile not in engines.PROFILES:
        raise HTTPException(400, f"unknown profile {profile!r}")
    adapter = body.get("adapter") or None
    try:
        manager.start(profile, adapter)
    except Exception as e:
        raise HTTPException(400, str(e))
    save_settings(profile=profile, adapter=adapter)
    return manager.info()


@app.post("/api/engine/stop")
def stop_engine():
    manager.stop()
    return manager.info()


# ---------------------------------------------------------------------------------- chats
_ID = re.compile(r"^[a-zA-Z0-9_-]{6,64}$")


def _chat_path(cid: str):
    if not _ID.match(cid):
        raise HTTPException(400, "bad chat id")
    return paths.CHATS / f"{cid}.json"


@app.get("/api/chats")
def list_chats():
    items = []
    for f in paths.CHATS.glob("*.json"):
        try:
            c = json.loads(f.read_text())
            items.append({"id": c["id"], "title": c.get("title") or "New chat", "updated": c.get("updated", 0)})
        except Exception:
            continue
    return sorted(items, key=lambda c: c["updated"], reverse=True)


@app.get("/api/chats/{cid}")
def get_chat(cid: str):
    p = _chat_path(cid)
    if not p.exists():
        raise HTTPException(404, "not found")
    return JSONResponse(json.loads(p.read_text()))


@app.put("/api/chats/{cid}")
async def put_chat(cid: str, req: Request):
    c = await req.json()
    c["id"], c["updated"] = cid, time.time()
    c.setdefault("created", c["updated"])
    tmp = _chat_path(cid).with_suffix(".tmp")
    tmp.write_text(json.dumps(c, ensure_ascii=False))
    tmp.replace(_chat_path(cid))
    return {"ok": True, "updated": c["updated"]}


@app.delete("/api/chats/{cid}")
def delete_chat(cid: str):
    p = _chat_path(cid)
    if p.exists():
        p.unlink()
    return {"ok": True}


@app.post("/api/chats")
def new_chat():
    return {"id": uuid.uuid4().hex[:16]}


# ---------------------------------------------------------------------------------- chat stream
def _sse(kind: str, value) -> str:
    return f"data: {json.dumps({'t': kind, 'v': value}, ensure_ascii=False)}\n\n"


def _openai_messages(messages: list[dict], system_prompt: str, vision: bool) -> tuple[list[dict], bool]:
    out, dropped = [], False
    if system_prompt.strip():
        out.append({"role": "system", "content": system_prompt.strip()})
    for m in messages:
        role, text = m.get("role"), m.get("content") or ""
        if role not in ("user", "assistant"):
            continue
        images = m.get("images") or []
        if role == "user" and images:
            if vision:
                parts = [{"type": "image_url", "image_url": {"url": u}} for u in images]
                out.append({"role": "user", "content": parts + [{"type": "text", "text": text}]})
                continue
            dropped = True
        out.append({"role": role, "content": text})
    return out, dropped


@app.post("/api/chat")
async def chat(req: Request):
    body = await req.json()
    if manager.status != "ready":
        raise HTTPException(409, "The model is still loading" if manager.status == "starting" else "No engine running")
    s = body.get("settings") or {}
    effort = s.get("reasoning_effort", "low")
    effort = effort if effort in EFFORTS else "low"
    info = manager.info()
    messages, dropped = _openai_messages(body.get("messages") or [], s.get("system_prompt", ""), info["vision"])
    payload = {  # no "model" field: mlx_lm.server would try to load it as a path
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": int(s.get("max_tokens") or 4096),
        "temperature": float(s.get("temperature", 1.0)),
        "top_p": float(s.get("top_p", 0.95)),
        "top_k": int(s.get("top_k", 64)),
        "reasoning_effort": effort,
        "chat_template_kwargs": {"reasoning_effort": effort},
        "timings_per_token": False,
    }
    url = f"http://127.0.0.1:{manager.port}/v1/chat/completions"
    raw_channels = info["engine"] == "mlx"

    async def stream():
        if dropped:
            yield _sse("notice", "Images were skipped: switch to the Vision engine to send pictures.")
        parser = ChannelParser() if raw_channels else None
        t0, first, last, usage, timings, finish = time.time(), None, None, None, None, None
        counts = {"reasoning": 0, "content": 0}
        LIVE.clear()
        LIVE.update(active=True, t0=t0, first=None, reasoning=0, content=0, last=LIVE.get("last"))
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10)) as client:
                async with client.stream("POST", url, json=payload) as r:
                    if r.status_code != 200:
                        err = (await r.aread()).decode(errors="ignore")[:500]
                        yield _sse("error", f"engine error {r.status_code}: {err}")
                        return
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        usage = obj.get("usage") or usage
                        timings = obj.get("timings") or timings
                        for ch in obj.get("choices") or []:
                            finish = ch.get("finish_reason") or finish
                            d = ch.get("delta") or {}
                            pieces = []
                            rc = d.get("reasoning_content") or d.get("reasoning")
                            if rc:
                                pieces.append(("reasoning", rc))
                            if d.get("content"):
                                pieces += parser.feed(d["content"]) if parser else [("content", d["content"])]
                            for kind, text in pieces:
                                if not text:
                                    continue
                                first = first or time.time()
                                last = time.time()
                                counts[kind] += 1
                                LIVE["first"] = first
                                LIVE[kind] = counts[kind]
                                yield _sse(kind, text)
                        if await req.is_disconnected():
                            return
            if parser:
                for kind, text in parser.flush():
                    yield _sse(kind, text)
        except httpx.HTTPError as e:
            yield _sse("error", f"lost connection to the engine: {e}")
            return
        finally:
            LIVE["active"] = False
        prof = engines.PROFILES.get(info["profile"] or "")
        stats = {"engine": info["profile"], "adapter": info["adapter"], "effort": effort,
                 "ttft_s": round((first or time.time()) - t0, 2), "elapsed_s": round(time.time() - t0, 1),
                 "finish": finish, "max_tokens": payload["max_tokens"], "ctx": prof.ctx if prof else None,
                 "reasoning_tokens": counts["reasoning"], "content_tokens": counts["content"]}
        if timings:  # llama.cpp reports exact numbers
            stats.update(prompt_tokens=timings.get("prompt_n"), prompt_tps=round(timings.get("prompt_per_second") or 0, 1),
                         completion_tokens=timings.get("predicted_n"),
                         tps=round(timings.get("predicted_per_second") or 0, 1))
            if timings.get("draft_n"):
                stats["draft_accept"] = round(timings["draft_n_accepted"] / timings["draft_n"], 3)
        else:
            n = (usage or {}).get("completion_tokens") or sum(counts.values())
            stats.update(prompt_tokens=(usage or {}).get("prompt_tokens"), completion_tokens=n)
            if first and last and last > first and n > 1:
                stats["tps"] = round((n - 1) / (last - first), 1)
        LIVE["last"] = stats
        yield _sse("stats", stats)
        yield _sse("done", None)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main(host: str = "127.0.0.1", port: int = 8765):
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
