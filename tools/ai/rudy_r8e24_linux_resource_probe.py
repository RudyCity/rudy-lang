#!/usr/bin/env python3
"""R8-E24 Linux Rudy native inference resource probe (NOT a model runtime).

Runs an existing first-party Rudy executable as an isolated child process;
never calls Ollama, llama.cpp, vLLM or Transformers. Collects native logs,
real cgroup limits/events, Linux process RSS and true child exit code.
Requires an explicit command, expected marker and bounded run.
No ports opened and no service stopped/restarted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import urllib.request
import urllib.parse
import signal
import subprocess
import sys
import time
from typing import Any

def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def numeric_file(path: Path) -> int | None:
    try:
        raw = path.read_text().strip()
        if raw == "max":
            return None
        n = int(raw)
        return n if n >= 0 else None
    except (OSError, ValueError):
        return None


def key_values(path: Path) -> dict[str, int]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    out = {}
    for line in lines:
        fields = line.split()
        if len(fields) == 2:
            try:
                out[fields[0]] = int(fields[1])
            except ValueError:
                pass
    return out


def inspect_cgroup(root: Path) -> dict[str, Any]:
    """Find Linux cgroup v2 (v1 metrics are explicitly unsupported)."""
    if (root / "cgroup.controllers").exists() or (root / "cpu.max").exists():
        cpu_data = (root / "cpu.max").read_text().split() if (root / "cpu.max").exists() else []
        quota = None
        period = None
        if len(cpu_data) == 2:
            try:
                quota = None if cpu_data[0] == "max" else int(cpu_data[0])
                period = int(cpu_data[1])
            except ValueError:
                pass
        effective_cpus = (quota / period) if quota is not None and period and period > 0 else None
        return {
            "version": 2, "root": str(root),
            "cpu_quota_us": quota, "cpu_period_us": period,
            "effective_cpu_quota": effective_cpus,
            "cpu_stat": key_values(root / "cpu.stat"),
            "memory_max_bytes": numeric_file(root / "memory.max"),
            "memory_current_bytes": numeric_file(root / "memory.current"),
            "memory_peak_bytes": numeric_file(root / "memory.peak"),
            "memory_events": key_values(root / "memory.events"),
            "cpuset_effective": (root / "cpuset.cpus.effective").read_text().strip()
                if (root / "cpuset.cpus.effective").exists() else None,
        }
    cpu_dir = next((p for p in (root / "cpu", root / "cpu,cpuacct", root)
                    if (p / "cpu.cfs_quota_us").exists()), None)
    mem_dir = next((p for p in (root / "memory", root)
                    if (p / "memory.limit_in_bytes").exists()), None)
    if cpu_dir is not None or mem_dir is not None:
        quota = numeric_file(cpu_dir / "cpu.cfs_quota_us") if cpu_dir else None
        period = numeric_file(cpu_dir / "cpu.cfs_period_us") if cpu_dir else None
        quota = quota if quota is not None and quota > 0 else None
        memory_max = numeric_file(mem_dir / "memory.limit_in_bytes") if mem_dir else None
        # cgroup v1 represents 'unlimited' using extremely large integers.
        if memory_max is not None and memory_max >= 2**60:
            memory_max = None
        stats = key_values(cpu_dir / "cpu.stat") if cpu_dir else {}
        events = {}
        if mem_dir:
            oom = key_values(mem_dir / "memory.oom_control")
            if "oom_kill" in oom:
                events["oom_kill"] = oom["oom_kill"]
            failcnt = numeric_file(mem_dir / "memory.failcnt")
            if failcnt is not None:
                events["max"] = failcnt
        cpuset = root / "cpuset" / "cpuset.cpus"
        return {
            "version": 1, "root": str(root),
            "cpu_quota_us": quota, "cpu_period_us": period,
            "effective_cpu_quota": quota / period if quota is not None and period and period > 0 else None,
            "cpu_stat": stats,
            "memory_max_bytes": memory_max,
            "memory_current_bytes": numeric_file(mem_dir / "memory.usage_in_bytes") if mem_dir else None,
            "memory_peak_bytes": numeric_file(mem_dir / "memory.max_usage_in_bytes") if mem_dir else None,
            "memory_events": events,
            "cpuset_effective": cpuset.read_text().strip() if cpuset.exists() else None,
            "note": "v1 throttled_time uses nanoseconds, not v2 throttled_usec.",
        }
    return {"version": "unavailable", "root": str(root),
            "reason": "No readable cgroup v1/v2 quota files at selected root; cannot certify quota."}


def field_delta(before: dict[str, int], after: dict[str, int], field: str) -> int | None:
    if field not in before or field not in after:
        return None
    diff = after[field] - before[field]
    return diff if diff >= 0 else None


def host_available_mib() -> float | None:
    kb = key_values(Path("/proc/meminfo")).get("MemAvailable")
    if kb is None:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
        except (OSError, ValueError, IndexError):
            return None
    return (kb / 1024) if kb is not None else None


def read_proc_memory(pid: int) -> dict[str, int]:
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except OSError:
        return {}
    out = {}
    for line in lines:
        if line.startswith(("VmRSS:", "VmHWM:", "VmSize:")):
            name, _, value = line.partition(":")
            try:
                out[name] = int(value.strip().split()[0]) * 1024
            except (ValueError, IndexError):
                pass
    return out


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no successful runs")
    v = (len(ordered) - 1) * p
    lo, hi = math.floor(v), math.ceil(v)
    return ordered[lo] * (hi - v) + ordered[hi] * (v - lo) if hi != lo else ordered[lo]


def cgroup_available_mib(state: dict[str, Any]) -> float | None:
    if state.get("version") not in (1, 2):
        return None
    limit = state.get("memory_max_bytes")
    used = state.get("memory_current_bytes")
    return max(0.0, (limit - used) / 2**20) if limit is not None and used is not None else None


def is_actual_4vcpu_8gib(state: dict[str, Any]) -> bool:
    """Require REAL cgroup quota readback, not host affinity or a filename."""
    if state.get("version") not in (1, 2):
        return False
    cpu = state.get("effective_cpu_quota")
    memory = state.get("memory_max_bytes")
    return (cpu is not None and 3.9 <= cpu <= 4.1 and
            memory is not None and 7.9 * 2**30 <= memory <= 8.1 * 2**30)


def probe_loopback_health(url: str) -> dict:
    from urllib.error import HTTPError, URLError
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("health check may ONLY target local loopback HTTP")
    # No proxy or cross-domain redirects permitted.
    class RefuseRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, request, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RefuseRedirect())
    t = time.monotonic()
    try:
        with opener.open(url, timeout=3) as response:
            status = response.status
    except HTTPError as error:
        status = error.code
    except (URLError, TimeoutError, OSError) as error:
        return {"ok": False, "error": type(error).__name__,
                "elapsed_ms": round((time.monotonic() - t) * 1000, 3)}
    return {"ok": status == 200, "http_status": status,
            "elapsed_ms": round((time.monotonic() - t) * 1000, 3)}


def verify_first_id_lines(log_text: str, expected_id: int | None,
                          expected_count: int | None) -> bool:
    if expected_id is None and expected_count is None:
        return True
    result_lines = [line for line in log_text.splitlines()
                    if line.startswith("RESULT ordinal=")]
    if expected_count is not None and len(result_lines) != expected_count:
        return False
    if expected_id is not None:
        if not result_lines:
            return False
        for line in result_lines:
            match = re.search(r"\bfirst_id=(\d+)\b", line)
            if match is None or int(match.group(1)) != expected_id:
                return False
    return True


def run_wave(cmd: list[str], input_file: Path | None, count: int, timeout: float,
             root: Path, log_dir: Path, wave: int, expected: str,
             health_url: str | None = None,
             expected_first_id: int | None = None,
             expected_result_count: int | None = None) -> dict:
    before = inspect_cgroup(root)
    health_before = probe_loopback_health(health_url) if health_url else None
    if health_before and not health_before["ok"]:
        raise RuntimeError("Existing local service failed health check; native Rudy probe cancelled")
    jobs = []
    begin = time.monotonic()
    for i in range(count):
        log_path = log_dir / f"wave{wave:02d}_client{i:02d}.log"
        log = log_path.open("wb")
        stdin = input_file.open("rb") if input_file else subprocess.DEVNULL
        proc = subprocess.Popen(cmd, stdin=stdin, stdout=log,
                                stderr=subprocess.STDOUT,
                                start_new_session=True)
        if input_file:
            stdin.close()
        log.close()
        jobs.append({"index": i, "pid": proc.pid, "proc": proc,
                     "start": time.monotonic(), "path": log_path,
                     "peak_rss": 0, "peak_hwm": 0, "status": "RUNNING"})
    deadline = time.monotonic() + timeout
    while any(job["proc"].poll() is None for job in jobs):
        for job in jobs:
            m = read_proc_memory(job["pid"])
            job["peak_rss"] = max(job["peak_rss"], m.get("VmRSS", 0))
            job["peak_hwm"] = max(job["peak_hwm"], m.get("VmHWM", 0))
        if time.monotonic() > deadline:
            for job in jobs:
                if job["proc"].poll() is None:
                    os.killpg(job["pid"], signal.SIGKILL)
                    job["status"] = "TIMEOUT"
            break
        time.sleep(.05)
    results = []
    for job in jobs:
        proc = job["proc"]
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(job["pid"], signal.SIGKILL)
            rc = proc.wait(timeout=5)
            job["status"] = "TIMEOUT"
        log_text = job["path"].read_text(errors="replace")
        model_outputs_valid = verify_first_id_lines(
            log_text, expected_first_id, expected_result_count)
        status = "TIMEOUT" if job["status"] == "TIMEOUT" else (
            "PASS" if rc == 0 and expected in log_text and model_outputs_valid
            else "FAILED")
        results.append({
            "client": job["index"], "status": status, "return_code": rc,
            "duration_s_upper_bound": round(time.monotonic() - job["start"], 3),
            "sampled_peak_rss_mib": round(job["peak_rss"] / 2**20, 2),
            "process_peak_hwm_mib": round(job["peak_hwm"] / 2**20, 2),
            "log_path": str(job["path"]),
            "expected_marker_found": expected in log_text,
            "expected_greedy_ids_verified": model_outputs_valid,
            "tail": log_text.splitlines()[-5:],
        })
    after = inspect_cgroup(root)
    cpu_delta = {
        k: field_delta(before.get("cpu_stat", {}), after.get("cpu_stat", {}), k)
        for k in ("nr_periods", "nr_throttled", "throttled_usec", "throttled_time")
    }
    memory_events = {
        k: field_delta(before.get("memory_events", {}), after.get("memory_events", {}), k)
        for k in ("low", "high", "max", "oom", "oom_kill")
    }
    health_after = probe_loopback_health(health_url) if health_url else None
    healthy = (not health_after or health_after["ok"])
    no_oom = all(memory_events[k] in (None, 0) for k in ("oom", "oom_kill", "max"))
    return {
        "health_before": health_before, "health_after": health_after,
        "wave": wave, "wall_s": round(time.monotonic()-begin, 3),
        "cgroup_before": before, "cgroup_after": after,
        "cgroup_cpu_stat_delta": cpu_delta, "cgroup_memory_events_delta": memory_events,
        "runs": results,
        "all_pass": all(r["status"] == "PASS" for r in results) and healthy and no_oom,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--arg", action="append", default=[])
    ap.add_argument("--stdin-file", type=Path)
    ap.add_argument("--expect-marker", required=True)
    ap.add_argument("--expected-first-id", type=int,
                    help="Optional official greedy first token ID required in EVERY RESULT")
    ap.add_argument("--expected-result-count", type=int,
                    help="Expected number of completed RESULT lines per Rudy process")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--model-sha256", default=None)
    ap.add_argument("--cgroup-root", type=Path, default=Path("/sys/fs/cgroup"))
    ap.add_argument("--concurrency", type=int, choices=(1, 2, 4), default=1)
    ap.add_argument("--repetitions", type=int, default=1)
    ap.add_argument("--timeout-s", type=float, default=150)
    ap.add_argument("--nice-level", type=int, default=0,
                    help="Optional Linux nice priority 0..19; low-priority benchmark on shared host")
    ap.add_argument("--min-available-mib", type=int, default=2048)
    ap.add_argument("--health-url",
                    help="Optional local Smart Seller /health, loopback HTTP only")
    ap.add_argument("--require-4vcpu-8gib", action="store_true",
                    help="Fail closed unless actual v1/v2 cgroup reads exact 4-vCPU/8-GiB CPU/RAM quota")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if not sys.platform.startswith("linux"):
        ap.error("Only Linux has the requested cgroup, procfs and process-group semantics")
    if not (1 <= args.repetitions <= 30 and 1 <= args.timeout_s <= 1800):
        ap.error("repetitions 1..30, timeout 1..1800 seconds")
    if not (0 <= args.nice_level <= 19):
        ap.error("nice priority must be 0..19 (never elevate benchmark priority)")
    if args.nice_level and not shutil.which("nice"):
        ap.error("Linux nice command is required for low-priority benchmark")
    if not args.expect_marker.strip():
        ap.error("exact nonblank expected success marker required")
    if args.expected_first_id is not None and args.expected_first_id < 0:
        ap.error("first token ID must be nonnegative")
    if args.expected_result_count is not None and args.expected_result_count < 1:
        ap.error("expected RESULT count must be positive")
    exe = args.exe.resolve()
    if not exe.is_file() or not os.access(exe, os.X_OK):
        ap.error("existing executable with execute permission required")
    if args.stdin_file and not args.stdin_file.is_file():
        ap.error("missing input file")
    if args.model_sha256 and not args.model:
        ap.error("model checksum requires --model")
    model_sha = None
    if args.model:
        if not args.model.is_file():
            ap.error("model missing")
        model_sha = file_sha(args.model)
        if args.model_sha256 and model_sha.lower() != args.model_sha256.lower():
            ap.error("model SHA mismatch; cannot run")
    quota = inspect_cgroup(args.cgroup_root)
    if args.require_4vcpu_8gib and args.cgroup_root.resolve() != Path("/sys/fs/cgroup").resolve():
        ap.error("Strict Instabox quota gate must read actual /sys/fs/cgroup, never synthetic fixtures")
    if args.require_4vcpu_8gib and not is_actual_4vcpu_8gib(quota):
        ap.error("Cannot certify: target 4-vCPU/8-GiB cgroup limits not observed")
    if args.health_url:
        try:
            probe_loopback_health(args.health_url)
        except ValueError as error:
            ap.error(str(error))
    free = host_available_mib()
    limit_free = cgroup_available_mib(quota)
    if limit_free is not None and limit_free < args.min_available_mib:
        ap.error(f"Not enough remaining *cgroup* memory: {limit_free:.1f} MiB")
    if free is None or free < args.min_available_mib:
        ap.error(f"Insufficient/verifiably unknown available RAM: {free} MiB")
    cmd = [str(exe)] + args.arg
    if args.nice_level:
        cmd = ["nice", "-n", str(args.nice_level)] + cmd
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.parent / (args.output.stem + "-logs")
    logs.mkdir(exist_ok=True)
    manifest = {
        "experiment": "R8-E24 first-party Rudy native Linux resource probe",
        "platform": sys.platform, "executable": str(exe),
        "executable_sha256": file_sha(exe),
        "command": cmd,
        "model": str(args.model) if args.model else None,
        "verified_model_sha256": model_sha,
        "concurrency": args.concurrency, "repetitions": args.repetitions,
        "min_available_mib": args.min_available_mib,
        "initial_available_mib": free,
        "initial_cgroup": quota,
        "strict_4vcpu_8gib_target_gate": args.require_4vcpu_8gib,
        "health_url": args.health_url,
        "nice_level": args.nice_level,
        "expected_first_id": args.expected_first_id,
        "expected_result_count": args.expected_result_count,
        "runs": [], "status": "RUNNING",
        "qualification": [
            "Independent Rudy process isolation; not a customer HTTP API latency measurement.",
            "Sampled process RSS may miss instant spikes; cgroup memory.peak is cumulative.",
            "Do not claim 4 vCPU/8 GiB unless actual cpu and memory cgroup limits are read.",
            "No model correctness beyond the user-supplied expected marker.",
        ],
    }
    args.output.write_text(json.dumps(manifest,indent=2)+"\n")
    for i in range(args.repetitions):
        current_host = host_available_mib()
        current_cgroup = cgroup_available_mib(inspect_cgroup(args.cgroup_root))
        if ((current_host is None or current_host < args.min_available_mib) or
                (current_cgroup is not None and current_cgroup < args.min_available_mib)):
            manifest["status"] = "NO_GO_LOW_MEMORY"
            break
        try:
            sample = run_wave(cmd, args.stdin_file, args.concurrency,
                              args.timeout_s, args.cgroup_root, logs, i,
                              args.expect_marker, args.health_url,
                              args.expected_first_id, args.expected_result_count)
        except RuntimeError as error:
            manifest["status"] = "NO_GO_HEALTH"
            manifest["error"] = str(error)
            break
        manifest["runs"].append(sample)
        manifest["status"] = "RUNNING" if sample["all_pass"] else "NO_GO_FAILED_RUN"
        args.output.write_text(json.dumps(manifest,indent=2)+"\n")
        print(f"wave {i+1}/{args.repetitions} {sample['wall_s']}s "
              f"PASS={sample['all_pass']}", flush=True)
        if not sample["all_pass"]:
            break
    results = [r for wave in manifest["runs"] for r in wave["runs"]]
    success = len(manifest["runs"])==args.repetitions and all(r["status"]=="PASS" for r in results)
    times = [w["wall_s"] for w in manifest["runs"] if w["all_pass"]]
    cgroups_valid = all(w["cgroup_after"]["version"] == 2 for w in manifest["runs"])
    manifest["summary"] = {
        "completed_processes": len(results),
        "passed_processes": sum(r["status"]=="PASS" for r in results),
        "sample_p50_wave_s": round(percentile(times, .5), 3) if times else None,
        "sample_p95_wave_s": round(percentile(times,.95), 3) if len(times)>=2 else None,
        "p95_release_eligible": len(times)>=30,
        "cgroup_v2_metrics_available": cgroups_valid,
        "cgroup_quotas_observed": all(
            w["cgroup_after"]["version"] in (1, 2)
            and w["cgroup_after"]["effective_cpu_quota"] is not None
            and w["cgroup_after"]["memory_max_bytes"] is not None
            for w in manifest["runs"]),
    }
    manifest["status"] = "PASS_SCOPED" if success else "NO_GO"
    args.output.write_text(json.dumps(manifest,indent=2)+"\n")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
