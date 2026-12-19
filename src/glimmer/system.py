"""Hardware and memory facts for this Mac (macOS only, no extra dependencies)."""
from __future__ import annotations

import platform
import re
import subprocess


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def chip() -> str:
    return _run("sysctl", "-n", "machdep.cpu.brand_string").strip() or platform.processor() or "unknown"


def ram_gib() -> float:
    out = _run("sysctl", "-n", "hw.memsize").strip()
    return int(out) / 2**30 if out.isdigit() else 0.0


def macos_version() -> str:
    return platform.mac_ver()[0] or "unknown"


def is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def gpu_budget_gib() -> float:
    """Metal's recommended max working set (what the GPU may keep resident) ~ 0.74 x RAM by default."""
    out = _run("sysctl", "-n", "iogpu.wired_limit_mb").strip()
    if out.isdigit() and int(out) > 0:
        return int(out) / 1024
    ram = ram_gib()
    return ram * (0.74 if ram <= 36 else 0.75)


def memory() -> dict:
    """Free / swap / wired memory, in GiB, plus macOS's own 'free percentage'."""
    vm = _run("vm_stat")
    page = 16384
    m = re.search(r"page size of (\d+)", vm)
    if m:
        page = int(m.group(1))

    def pages(label: str) -> float:
        mm = re.search(rf"{label}:\s+(\d+)", vm)
        return int(mm.group(1)) * page / 2**30 if mm else 0.0

    swap = _run("sysctl", "-n", "vm.swapusage")
    sm = re.search(r"used = ([\d.]+)M", swap)
    mp = _run("memory_pressure")
    fm = re.search(r"free percentage:\s*(\d+)%", mp)
    return {
        "ram_gib": round(ram_gib(), 1),
        "free_pct": int(fm.group(1)) if fm else None,
        "wired_gib": round(pages("Pages wired down"), 2),
        "compressed_gib": round(pages("Pages occupied by compressor"), 2),
        "swap_used_gib": round(float(sm.group(1)) / 1024, 2) if sm else None,
        "pressure": _pressure(),
    }


def _pressure() -> str | None:
    level = _run("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip()
    return {"1": "normal", "2": "warning", "4": "critical"}.get(level)


def top_memory_apps(n: int = 6) -> list[dict]:
    """Biggest memory users, with helper processes grouped under their app (e.g. all of Chrome's)."""
    out = _run("top", "-l", "1", "-o", "mem", "-n", "80", "-stats", "pid,mem")
    usage: dict[int, float] = {}
    for line in out.splitlines():
        mm = re.match(r"\s*(\d+)\s+([\d.]+)([BKMGT])\+?\s*$", line)
        if mm:
            pid, val, unit = mm.groups()
            usage[int(pid)] = float(val) * {"B": 1 / 2**30, "K": 1 / 2**20, "M": 1 / 2**10, "G": 1, "T": 1024}[unit]
    if not usage:
        return []
    paths = {}
    for line in _run("ps", "-o", "pid=,comm=", "-p", ",".join(map(str, usage))).splitlines():
        mm = re.match(r"\s*(\d+)\s+(.+)$", line)
        if mm:
            paths[int(mm.group(1))] = mm.group(2).strip()
    groups: dict[str, dict] = {}
    for pid, gib in usage.items():
        path = paths.get(pid, "")
        if pid == 0 or not path:                          # the kernel, or a process that already exited
            continue
        app = re.search(r"/([^/]+?)\.app/", path)          # outermost .app bundle = the app the user sees
        name = app.group(1) if app else (path.rsplit("/", 1)[-1] or str(pid))
        if name in ("kernel_task", "WindowServer", "launchd"):
            continue
        key = name if app else f"{name}#{pid}"            # command-line tools stay one row per process
        g = groups.setdefault(key, {"name": name, "gib": 0.0, "pids": []})
        g["gib"] += gib
        g["pids"].append(pid)
    rows = sorted(groups.values(), key=lambda g: g["gib"], reverse=True)
    return [{"name": g["name"], "gib": round(g["gib"], 2), "pid": g["pids"][0], "pids": g["pids"]}
            for g in rows if g["gib"] >= 0.3][:n]


def summary() -> dict:
    return {"chip": chip(), "macos": macos_version(), "apple_silicon": is_apple_silicon(),
            "gpu_budget_gib": round(gpu_budget_gib(), 1), **memory()}
