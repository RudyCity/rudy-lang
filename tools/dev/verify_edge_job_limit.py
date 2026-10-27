#!/usr/bin/env python3
"""Run Rudy under a REAL Windows Job Object memory limit.

Unlike --ram-budget (planning estimate), JOB_OBJECT_LIMIT_PROCESS_MEMORY is
enforced by Windows. The child starts suspended and is assigned before running.
Requires pywin32; no global memory settings, paging file or GPU driver changes.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def main():
    if sys.platform != "win32":
        raise SystemExit("This harness requires Windows Job Objects.")
    import win32api
    import win32event
    import win32job
    import win32process

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-mib", type=int, default=768)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--dll", default="build/llama-edge-cpu/bin/Release/llama.dll")
    parser.add_argument("--model", default="models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--gpu-layers", default="0")
    parser.add_argument("--ctx", default="auto")
    parser.add_argument("--no-tiered", action="store_true")
    args = parser.parse_args()
    if not 128 <= args.limit_mib <= 65536:
        raise SystemExit("Memory cap must be in 128..65536 MiB")
    model = (ROOT / args.model).resolve()
    binary = (ROOT / "build/Release/rudy.exe").resolve()
    dll = (ROOT / args.dll).resolve()
    if not binary.is_file() or not model.is_file() or not dll.is_file():
        raise SystemExit("Missing Rudy, model GGUF or ABI-matching llama.dll")
    environ = dict(os.environ)
    environ["RUDY_LLAMA_DLL"] = str(dll)
    cmd = [str(binary), "run-model", str(model), "--prompt",
           "What is 2+2? Answer with one digit.", "--max-tokens", "8",
           "--gpu-layers", args.gpu_layers, "--ctx", args.ctx,
           "--ram-budget", str(args.limit_mib / 1024)]
    if not args.no_tiered:
        cmd.append("--tiered")
    if args.gpu_layers == "0":
        cmd.extend(["--vram-budget", "0"])

    job = win32job.CreateJobObject(None, "")
    limits = win32job.QueryInformationJobObject(
        job, win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] |= (
        win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY |
        win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
    limits["ProcessMemoryLimit"] = args.limit_mib * 1024 * 1024
    win32job.SetInformationJobObject(
        job, win32job.JobObjectExtendedLimitInformation, limits)

    si = win32process.STARTUPINFO()
    proc = thread = None
    try:
        command_line = subprocess.list2cmdline(cmd)
        proc, thread, pid, tid = win32process.CreateProcess(
            None, command_line, None, None, False,
            win32process.CREATE_SUSPENDED, environ, str(ROOT), si)
        # Crucially, a suspended process cannot allocate model weights
        # before it is contained by the job object.
        win32job.AssignProcessToJobObject(job, proc)
        print(f"Windows Job Object active: limit={args.limit_mib} MiB, "
              f"child_pid={pid}", flush=True)
        win32process.ResumeThread(thread)
        status = win32event.WaitForSingleObject(proc, args.timeout * 1000)
        if status == win32event.WAIT_TIMEOUT:
            win32process.TerminateProcess(proc, 124)
            raise RuntimeError("Timed out; child terminated")
        code = win32process.GetExitCodeProcess(proc)
        info = win32job.QueryInformationJobObject(
            job, win32job.JobObjectExtendedLimitInformation)
        peak = info["PeakProcessMemoryUsed"] / 1048576
        print(f"Exit={code}, peak process commit={peak:.1f} MiB, "
              f"OS memory ceiling={args.limit_mib} MiB", flush=True)
        if code:
            raise SystemExit(code)
    finally:
        if thread is not None:
            win32api.CloseHandle(thread)
        if proc is not None:
            win32api.CloseHandle(proc)
        win32api.CloseHandle(job)

if __name__ == "__main__":
    main()
