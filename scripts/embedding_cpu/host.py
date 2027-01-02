"""Read-only CPU inventory and process boundaries. No privileged counters."""
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

MAC = sys.platform == "darwin"
CPU = Path("/sys/devices/system/cpu")


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def command(*args):
    try:
        r = subprocess.run(args, text=True, capture_output=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def cpus(text):
    result = set()
    for group in text.split(","):
        if group:
            lo, _, hi = group.partition("-")
            result.update(range(int(lo), int(hi or lo) + 1))
    return result


def inventory(pin):
    info = {"system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "logical": os.cpu_count()}
    if pin:
        if not hasattr(os, "sched_setaffinity"):
            raise ValueError("CPU affinity is unavailable")
        mask = cpus(pin)
        if not mask or not mask <= os.sched_getaffinity(0):
            raise ValueError("requested CPUs outside the allowed set")
        os.sched_setaffinity(0, mask)
        if os.sched_getaffinity(0) != mask:
            raise ValueError("CPU affinity differs")
    if MAC:
        data = dict(line.split(": ", 1) for line in command(
            "sysctl", "hw", "machdep.cpu").splitlines() if ": " in line)
        levels = [int(data[f"hw.perflevel{i}.physicalcpu"])
                  for i in range(int(data.get("hw.nperflevels", 0)))
                  if f"hw.perflevel{i}.physicalcpu" in data]
        info.update(cpu=data.get("machdep.cpu.brand_string"), core_groups=levels,
                    physical=int(data.get("hw.physicalcpu", os.cpu_count() or 1)),
                    performance=int(data.get("hw.perflevel0.physicalcpu", 0)),
                    flags=sorted(k[12:] for k, v in data.items()
                                 if k.startswith("hw.optional.") and v == "1"),
                    affinity=None)
    else:
        allowed = os.sched_getaffinity(0)
        topo = set()
        for i in allowed:
            path = CPU / f"cpu{i}/topology"
            topo.add(read(path / "thread_siblings_list") or str(i))
        raw = read(Path("/proc/cpuinfo"))
        flags = re.findall(r"^(?:flags|Features)\s*:\s*(.*)$", raw, re.M)
        names = re.findall(r"^(?:model name|Model|Hardware)\s*:\s*(.*)$", raw, re.M)
        performance = cpus(read(Path("/sys/bus/event_source/devices/cpu_core/cpus")))
        info.update(cpu=names[0] if names else read(Path("/proc/device-tree/model")).strip("\0"),
                    physical=len(topo), affinity=sorted(allowed),
                    performance=sum(bool(cpus(g) & performance) for g in topo),
                    flags=sorted(set.intersection(*(set(f.split()) for f in flags))) if flags else [])
    return info


def available():
    if MAC:
        raw = command("vm_stat")
        page = re.search(r"page size of (\d+) bytes", raw)
        free = re.findall(r"Pages (?:free|inactive):\s*(\d+)", raw)
        return int(page[1]) * sum(map(int, free)) if page and free else None
    limits = []
    m = re.search(r"^MemAvailable:\s*(\d+) kB", read(Path("/proc/meminfo")), re.M)
    if m:
        limits.append(int(m[1]) * 1024)
    root = Path("/sys/fs/cgroup")
    group = next((s[3:] for s in read(Path("/proc/self/cgroup")).splitlines()
                  if s.startswith("0::")), "/")
    directory = root / group.lstrip("/")
    if ".." in directory.parts or not directory.exists():
        directory = root
    while directory.is_relative_to(root):
        cap, used = (read(directory / ("memory." + key)) for key in ("max", "current"))
        if cap.isdecimal() and used.isdecimal():
            limits.append(max(0, int(cap) - int(used)))
        directory = directory.parent
    return min(limits, default=None)


def boundary():
    def numbers(pattern):
        return {p.parent.name: int(s) for p in Path("/sys").glob(pattern)
                if (s := read(p)).lstrip("-").isdecimal()}

    if MAC:
        hz = command("sysctl", "-n", "hw.cpufrequency")
        clocks = {"reported": int(hz) // 1000} if hz.isdecimal() else {}
        temps = {}
    else:
        clocks = numbers("devices/system/cpu/cpufreq/policy*/scaling_cur_freq")
        temps = numbers("class/thermal/thermal_zone*/temp")
    return {"time_ns": time.time_ns(), "clock_khz": clocks or None,
            "temperature_millicelsius": temps or None, "available_bytes": available()}
