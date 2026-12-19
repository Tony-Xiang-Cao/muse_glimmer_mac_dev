"""Live hardware stats for the playground's "Stats for nerds" panel.

Everything here is read without sudo and without spawning processes (it is polled every second):

  CPU          per-core load from the Mach kernel (host_processor_info)
  GPU          utilization and memory from the GPU driver's PerformanceStatistics (IORegistry)
  memory       VM page counts, swap, and macOS's own "memory free" percentage (kern.memorystatus_level)
  temperature  die, SSD and battery sensors via IOHIDEventSystemClient. This is a private macOS API,
               so it is optional: if it is missing or changes, the panel just leaves temperatures out
  thermal      the public thermal-pressure level (OSThermalNotification), as macOS sees it
  process      the engine's memory footprint and CPU use (proc_pid_rusage)
"""
from __future__ import annotations

import ctypes
import ctypes.util
import threading
import time

_lock = threading.Lock()
_libc = ctypes.CDLL(ctypes.util.find_library("c"))
_cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_io = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
_vp = ctypes.c_void_p
_UTF8 = 0x08000100
GIB = 2**30


def _sig(lib, name, res, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = res, list(args)
    return fn


_sig(_libc, "mach_host_self", ctypes.c_uint)
_sig(_libc, "host_processor_info", ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_uint),
     ctypes.POINTER(ctypes.POINTER(ctypes.c_uint)), ctypes.POINTER(ctypes.c_uint))
_sig(_libc, "host_statistics64", ctypes.c_int, ctypes.c_uint, ctypes.c_int, _vp, ctypes.POINTER(ctypes.c_uint))
_sig(_libc, "vm_deallocate", ctypes.c_int, ctypes.c_uint, _vp, ctypes.c_size_t)
_sig(_libc, "sysctlbyname", ctypes.c_int, ctypes.c_char_p, _vp, ctypes.POINTER(ctypes.c_size_t), _vp, ctypes.c_size_t)
_sig(_libc, "notify_register_check", ctypes.c_uint32, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int))
_sig(_libc, "notify_get_state", ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64))
_sig(_libc, "proc_pid_rusage", ctypes.c_int, ctypes.c_int, ctypes.c_int, _vp)
_TASK = ctypes.c_uint.in_dll(_libc, "mach_task_self_").value

_sig(_cf, "CFStringCreateWithCString", _vp, _vp, ctypes.c_char_p, ctypes.c_uint32)
_sig(_cf, "CFStringGetCString", ctypes.c_bool, _vp, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32)
_sig(_cf, "CFNumberCreate", _vp, _vp, ctypes.c_int, _vp)
_sig(_cf, "CFNumberGetValue", ctypes.c_bool, _vp, ctypes.c_int, _vp)
_sig(_cf, "CFDictionaryCreate", _vp, _vp, ctypes.POINTER(_vp), ctypes.POINTER(_vp), ctypes.c_long, _vp, _vp)
_sig(_cf, "CFDictionaryGetValue", _vp, _vp, _vp)
_sig(_cf, "CFArrayGetCount", ctypes.c_long, _vp)
_sig(_cf, "CFArrayGetValueAtIndex", _vp, _vp, ctypes.c_long)
_sig(_cf, "CFRelease", None, _vp)
_sig(_io, "IOServiceMatching", _vp, ctypes.c_char_p)
_sig(_io, "IOServiceGetMatchingService", ctypes.c_uint, ctypes.c_uint, _vp)
_sig(_io, "IORegistryEntryCreateCFProperty", _vp, ctypes.c_uint, _vp, _vp, ctypes.c_uint32)


def _cfstr(text: str):
    return _cf.CFStringCreateWithCString(None, text.encode(), _UTF8)


def _sysctl(name: str, ctype):
    value, size = ctype(), ctypes.c_size_t(ctypes.sizeof(ctype))
    if _libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
        return None
    return value


def _sysctl_str(name: str) -> str:
    buf, size = ctypes.create_string_buffer(64), ctypes.c_size_t(64)
    if _libc.sysctlbyname(name.encode(), buf, ctypes.byref(size), None, 0) != 0:
        return ""
    return buf.value.decode(errors="ignore")


# ------------------------------------------------------------------------------------------------ CPU
_prev_ticks: list | None = None


def _cpu_ticks() -> list[tuple[int, int, int, int]]:
    n, info, cnt = ctypes.c_uint(), ctypes.POINTER(ctypes.c_uint)(), ctypes.c_uint()
    if _libc.host_processor_info(_libc.mach_host_self(), 2, ctypes.byref(n), ctypes.byref(info), ctypes.byref(cnt)) != 0:
        return []
    try:
        return [tuple(info[i * 4 + s] for s in range(4)) for i in range(n.value)]   # user, system, idle, nice
    finally:
        _libc.vm_deallocate(_TASK, ctypes.cast(info, _vp), cnt.value * 4)


def cpu() -> dict:
    global _prev_ticks
    now = _cpu_ticks()
    prev = _prev_ticks
    if not prev or len(prev) != len(now):
        time.sleep(0.15)
        prev, now = now, _cpu_ticks()
    _prev_ticks = now
    cores = []
    for a, b in zip(prev, now):
        d = [(b[i] - a[i]) % 2**32 for i in range(4)]
        cores.append(round(100 * (d[0] + d[1] + d[3]) / max(1, sum(d)), 1))
    levels = []
    for i in range(4):
        count = _sysctl(f"hw.perflevel{i}.logicalcpu", ctypes.c_int)
        if not count:
            break
        levels.append({"name": _sysctl_str(f"hw.perflevel{i}.name") or f"level {i}", "count": count.value})
    return {"total": round(sum(cores) / max(1, len(cores)), 1), "cores": cores, "levels": levels}


# ------------------------------------------------------------------------------------------------ memory
class _VMStats64(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint) for n in ("free", "active", "inactive", "wire")] + \
        [(n, ctypes.c_uint64) for n in ("zero_fill", "reactivations", "pageins", "pageouts", "faults", "cow_faults",
                                         "lookups", "hits", "purges")] + \
        [(n, ctypes.c_uint) for n in ("purgeable", "speculative")] + \
        [(n, ctypes.c_uint64) for n in ("decompressions", "compressions", "swapins", "swapouts")] + \
        [(n, ctypes.c_uint) for n in ("compressor", "throttled", "external", "internal")] + \
        [("uncompressed_in_compressor", ctypes.c_uint64)]


class _SwapUsage(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_int32)]


_prev_vm: tuple[float, int, int] | None = None


def memory() -> dict:
    global _prev_vm
    vm, count = _VMStats64(), ctypes.c_uint(ctypes.sizeof(_VMStats64) // 4)
    if _libc.host_statistics64(_libc.mach_host_self(), 4, ctypes.byref(vm), ctypes.byref(count)) != 0:
        return {}
    page = (_sysctl("hw.pagesize", ctypes.c_int64) or ctypes.c_int64(16384)).value
    total = (_sysctl("hw.memsize", ctypes.c_uint64) or ctypes.c_uint64(0)).value
    swap = _sysctl("vm.swapusage", _SwapUsage)
    level = _sysctl("kern.memorystatus_level", ctypes.c_int)
    pressure = _sysctl("kern.memorystatus_vm_pressure_level", ctypes.c_int)
    t = time.monotonic()
    swap_in_rate = swap_out_rate = 0.0
    if _prev_vm and t > _prev_vm[0]:
        dt = t - _prev_vm[0]
        swap_in_rate = (vm.swapins - _prev_vm[1]) * page / dt / 2**20
        swap_out_rate = (vm.swapouts - _prev_vm[2]) * page / dt / 2**20
    _prev_vm = (t, vm.swapins, vm.swapouts)
    app = max(0, vm.internal - vm.purgeable) * page
    return {
        "total_gib": round(total / GIB, 1),
        "used_gib": round((app + (vm.wire + vm.compressor) * page) / GIB, 2),   # what Activity Monitor calls "Memory Used"
        "app_gib": round(app / GIB, 2),
        "wired_gib": round(vm.wire * page / GIB, 2),
        "compressed_gib": round(vm.compressor * page / GIB, 2),
        "cached_gib": round((vm.external + vm.purgeable) * page / GIB, 2),
        "free_pct": level.value if level else None,
        # macOS's own verdict (Activity Monitor's green / yellow / red). Low "free" alone is fine when the model is
        # wired on purpose; swapping and this level are what hurt.
        "pressure": {1: "normal", 2: "warning", 4: "critical"}.get(pressure.value, "normal") if pressure else None,
        "swap_used_gib": round(swap.used / GIB, 2) if swap else None,
        "swap_in_mbs": round(max(0.0, swap_in_rate), 1),
        "swap_out_mbs": round(max(0.0, swap_out_rate), 1),
    }


# ------------------------------------------------------------------------------------------------ GPU
_gpu_service = 0
_gpu_static: dict = {}
_GPU_KEYS = {"util": "Device Utilization %", "renderer": "Renderer Utilization %", "tiler": "Tiler Utilization %",
             "in_use": "In use system memory", "alloc": "Alloc system memory"}


def _cf_int(dct, key: str):
    ref = _cfstr(key)
    try:
        val = _cf.CFDictionaryGetValue(dct, ref)
        out = ctypes.c_int64()
        return out.value if val and _cf.CFNumberGetValue(val, 4, ctypes.byref(out)) else None
    finally:
        _cf.CFRelease(ref)


def gpu() -> dict:
    global _gpu_service
    if not _gpu_service:
        _gpu_service = _io.IOServiceGetMatchingService(0, _io.IOServiceMatching(b"IOAccelerator"))
        if not _gpu_service:
            return {}
        for key, name in (("cores", "gpu-core-count"),):
            ref = _cfstr(name)
            prop = _io.IORegistryEntryCreateCFProperty(_gpu_service, ref, None, 0)
            _cf.CFRelease(ref)
            if prop:
                v = ctypes.c_int64()
                if _cf.CFNumberGetValue(prop, 4, ctypes.byref(v)):
                    _gpu_static[key] = v.value
                _cf.CFRelease(prop)
    ref = _cfstr("PerformanceStatistics")
    stats = _io.IORegistryEntryCreateCFProperty(_gpu_service, ref, None, 0)
    _cf.CFRelease(ref)
    if not stats:
        return dict(_gpu_static)
    try:
        v = {k: _cf_int(stats, name) for k, name in _GPU_KEYS.items()}
    finally:
        _cf.CFRelease(stats)
    out = dict(_gpu_static)
    out.update(util=v["util"], renderer=v["renderer"], tiler=v["tiler"],
               in_use_gib=round(v["in_use"] / GIB, 2) if v["in_use"] is not None else None,
               alloc_gib=round(v["alloc"] / GIB, 2) if v["alloc"] is not None else None)
    return out


# ------------------------------------------------------------------------------------------------ temperature
_hid = {"tried": False, "client": None, "services": None}
_temp_cache: tuple[float, dict] = (0.0, {})


def _hid_services():
    if _hid["tried"]:
        return _hid["services"]
    _hid["tried"] = True
    try:
        _sig(_io, "IOHIDEventSystemClientCreate", _vp, _vp)
        _sig(_io, "IOHIDEventSystemClientSetMatching", ctypes.c_int, _vp, _vp)
        _sig(_io, "IOHIDEventSystemClientCopyServices", _vp, _vp)
        _sig(_io, "IOHIDServiceClientCopyProperty", _vp, _vp, _vp)
        _sig(_io, "IOHIDServiceClientCopyEvent", _vp, _vp, ctypes.c_int64, ctypes.c_int32, ctypes.c_int64)
        _sig(_io, "IOHIDEventGetFloatValue", ctypes.c_double, _vp, ctypes.c_int32)
    except AttributeError:          # the private API went away: no temperatures
        return None
    page, usage = ctypes.c_int32(0xFF00), ctypes.c_int32(5)          # Apple vendor page, temperature sensors
    keys = (_vp * 2)(_cfstr("PrimaryUsagePage"), _cfstr("PrimaryUsage"))
    vals = (_vp * 2)(_cf.CFNumberCreate(None, 3, ctypes.byref(page)), _cf.CFNumberCreate(None, 3, ctypes.byref(usage)))
    kcb = ctypes.addressof(ctypes.c_char.in_dll(_cf, "kCFTypeDictionaryKeyCallBacks"))
    vcb = ctypes.addressof(ctypes.c_char.in_dll(_cf, "kCFTypeDictionaryValueCallBacks"))
    match = _cf.CFDictionaryCreate(None, keys, vals, 2, kcb, vcb)
    client = _io.IOHIDEventSystemClientCreate(None)
    if not client:
        return None
    _io.IOHIDEventSystemClientSetMatching(client, match)
    services = _io.IOHIDEventSystemClientCopyServices(client)
    if not services:
        return None
    product = _cfstr("Product")
    named = []
    for i in range(_cf.CFArrayGetCount(services)):
        svc = _cf.CFArrayGetValueAtIndex(services, i)
        ref = _io.IOHIDServiceClientCopyProperty(svc, product)
        name = ""
        if ref:
            buf = ctypes.create_string_buffer(128)
            if _cf.CFStringGetCString(ref, buf, 128, _UTF8):
                name = buf.value.decode(errors="ignore")
            _cf.CFRelease(ref)
        named.append((name, svc))
    _hid.update(client=client, services=named, keep=(services, match, keys, vals))   # keep CF objects alive
    return named


def temperatures() -> dict:
    """SoC die (average and hottest sensor), SSD and battery temperature in °C; {} if unavailable."""
    global _temp_cache
    if time.monotonic() - _temp_cache[0] < 2:
        return _temp_cache[1]
    services = _hid_services()
    if not services:
        return {}
    groups: dict[str, list[float]] = {"die": [], "ssd": [], "battery": []}
    for name, svc in services:
        group = "die" if "tdie" in name else "ssd" if "NAND" in name else "battery" if "battery" in name else None
        if not group:
            continue
        ev = _io.IOHIDServiceClientCopyEvent(svc, 15, 0, 0)            # kIOHIDEventTypeTemperature
        if not ev:
            continue
        value = _io.IOHIDEventGetFloatValue(ev, 15 << 16)
        _cf.CFRelease(ev)
        if -20 < value < 150:                                           # some sensors report nonsense
            groups[group].append(value)
    out = {}
    if groups["die"]:
        out.update(soc_avg_c=round(sum(groups["die"]) / len(groups["die"]), 1), soc_max_c=round(max(groups["die"]), 1))
    if groups["ssd"]:
        out["ssd_c"] = round(max(groups["ssd"]), 1)
    if groups["battery"]:
        out["battery_c"] = round(max(groups["battery"]), 1)
    _temp_cache = (time.monotonic(), out)
    return out


_pressure_token: ctypes.c_int | None = None
PRESSURE = ["nominal", "moderate", "heavy", "trapping", "sleeping"]


def thermal_pressure() -> str | None:
    global _pressure_token
    if _pressure_token is None:
        tok = ctypes.c_int()
        if _libc.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(tok)) != 0:
            return None
        _pressure_token = tok
    state = ctypes.c_uint64()
    if _libc.notify_get_state(_pressure_token, ctypes.byref(state)) != 0:
        return None
    return PRESSURE[state.value] if state.value < len(PRESSURE) else str(state.value)


# ------------------------------------------------------------------------------------------------ engine process
class _RUsageV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime",
        "diskio_bytesread", "diskio_byteswritten")]


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_tb = _Timebase()
_sig(_libc, "mach_timebase_info", ctypes.c_int, ctypes.POINTER(_Timebase))(ctypes.byref(_tb))
_prev_proc: dict[int, tuple[float, int]] = {}


def process(pid: int | None) -> dict:
    if not pid:
        return {}
    ru = _RUsageV2()
    if _libc.proc_pid_rusage(int(pid), 2, ctypes.byref(ru)) != 0:
        return {}
    cpu_ns = (ru.user_time + ru.system_time) * _tb.numer // max(1, _tb.denom)
    t = time.monotonic()
    pct = None
    if pid in _prev_proc and t > _prev_proc[pid][0]:
        pct = round(100 * (cpu_ns - _prev_proc[pid][1]) / 1e9 / (t - _prev_proc[pid][0]), 1)
    _prev_proc[pid] = (t, cpu_ns)
    return {"pid": pid, "footprint_gib": round(ru.phys_footprint / GIB, 2), "cpu_pct": pct}


def snapshot(engine_pid: int | None = None) -> dict:
    with _lock:
        out = {"t": time.time(), "cpu": cpu(), "memory": memory(), "gpu": gpu(), "process": process(engine_pid)}
        try:
            out["thermal"] = {"pressure": thermal_pressure(), **temperatures()}
        except Exception:                       # private API trouble must never break the panel
            out["thermal"] = {"pressure": thermal_pressure()}
        return out


if __name__ == "__main__":                       # python -m glimmer.nerdstats
    import json
    snapshot()
    time.sleep(1)
    print(json.dumps(snapshot(), indent=1))
