#!/usr/bin/env python3
"""Benchmark llama-server configurations for Muse Glimmer 1.5 on this Mac.

Starts llama-server with the given extra flags, waits until it is ready, sends a fixed set of chat
prompts through the OpenAI-compatible API, and reports prompt / decode throughput, DFlash draft
acceptance and peak wired (GPU-resident) memory. One JSON line per run is appended to
logs/bench_results.jsonl.

Example:
  .venv/bin/python scripts/bench_server.py --label dflash-n7 -- \
      -md models/.../dflash-...gguf --spec-type draft-dflash --spec-draft-n-max 7
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "third_party/llama.cpp/build/bin/llama-server")
MODEL = os.path.join(ROOT, "models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

PROMPTS = {
    "code": "Write a Python function `parse_duration(s: str) -> int` that converts ISO-8601 durations "
            "like 'PT1H30M' or 'P2DT3H' into seconds, raising ValueError on bad input. Include a few pytest tests.",
    "explain": "Explain how the KV cache works in transformer inference and why grouped-query attention "
               "reduces its memory footprint. Use a short worked example with numbers.",
    "json": "Return only a JSON array of 6 objects describing European capitals with keys name, country, "
            "population_millions and fun_fact.",
    "story": "Write a 250-word short story about a lighthouse keeper who discovers that the light is "
             "signalling to something far out at sea.",
}


def long_prompt() -> str:
    """~3-4k token prompt to measure prefill throughput."""
    path = os.path.join(ROOT, "third_party/llama.cpp/docs/build.md")
    text = open(path, encoding="utf-8", errors="ignore").read()[:14000]
    return "Summarize the following document in 5 bullet points.\n\n" + text


def wired_gib() -> float:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = 16384
    for line in out.splitlines():
        if "page size of" in line:
            page = int(line.split("page size of")[1].split()[0])
        if line.startswith("Pages wired down"):
            return int(line.split(":")[1].strip().rstrip(".")) * page / 2**30
    return 0.0


def swap_used_mib() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used =")[1].split("M")[0])


def chat(port, content, max_tokens, effort, temp, timeout=900):
    body = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 64,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--prompts", default="code,explain,json,story,long")
    ap.add_argument("--base", default="-ngl 999 -fa on -c 16384 -np 1 --jinja",
                    help="flags shared by every run")
    ap.add_argument("server_args", nargs=argparse.REMAINDER, help="extra llama-server flags after --")
    a = ap.parse_args()
    extra = [x for x in a.server_args if x != "--"]

    cmd = [BIN, "-m", MODEL, *shlex.split(a.base), *extra, "--host", "127.0.0.1", "--port", str(a.port)]
    log_path = os.path.join(ROOT, "logs", f"bench_{a.label}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    swap0 = swap_used_mib()
    t0 = time.time()
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
    peak = {"wired": 0.0}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            peak["wired"] = max(peak["wired"], wired_gib())
            time.sleep(0.5)

    threading.Thread(target=sampler, daemon=True).start()
    try:
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"server exited early, see {log_path}")
            if "listening on" in open(log_path, errors="ignore").read():
                break
            if time.time() - t0 > 300:
                raise SystemExit("server did not start in 300 s")
            time.sleep(0.5)
        load_s = time.time() - t0
        chat(a.port, "Say hi.", 8, a.effort, a.temp)  # warm-up

        rows = []
        for name in a.prompts.split(","):
            content = long_prompt() if name == "long" else PROMPTS[name]
            mt = 64 if name == "long" else a.max_tokens
            r = chat(a.port, content, mt, a.effort, a.temp)
            t = r.get("timings", {})
            dn, da = t.get("draft_n", 0) or 0, t.get("draft_n_accepted", 0) or 0
            rows.append(dict(prompt=name, prompt_n=t.get("prompt_n"), pp_tps=round(t.get("prompt_per_second", 0), 1),
                             gen_n=t.get("predicted_n"), gen_ms=t.get("predicted_ms"),
                             tg_tps=round(t.get("predicted_per_second", 0), 2),
                             draft_n=dn, accepted=da, accept=round(da / dn, 3) if dn else None))
            print(f"  {name:8s} pp {rows[-1]['pp_tps']:7.1f} t/s ({rows[-1]['prompt_n']} tok) | "
                  f"tg {rows[-1]['tg_tps']:6.2f} t/s ({rows[-1]['gen_n']} tok) | "
                  f"draft acc {rows[-1]['accept']}", flush=True)
    finally:
        stop.set()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()

    gen = [r for r in rows if r["prompt"] != "long"]
    tg = sum(r["gen_n"] for r in gen) / (sum(r["gen_ms"] for r in gen) / 1000) if gen else None
    pp_long = next((r["pp_tps"] for r in rows if r["prompt"] == "long"), None)
    summary = dict(label=a.label, args=" ".join(extra), base=a.base, temp=a.temp, effort=a.effort,
                   tg_tps=round(tg, 2) if tg else None, pp_long_tps=pp_long,
                   peak_wired_gib=round(peak["wired"], 2), swap_delta_mib=round(swap_used_mib() - swap0),
                   load_s=round(load_s, 1), rows=rows)
    print(f"== {a.label}: decode {summary['tg_tps']} t/s | prefill(long) {pp_long} t/s | "
          f"peak wired {summary['peak_wired_gib']} GiB | swap +{summary['swap_delta_mib']} MiB")
    with open(os.path.join(ROOT, "logs", "bench_results.jsonl"), "a") as f:
        f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
