#!/usr/bin/env python3
"""Real edge-memory smoke tests. Never mocks inference or resource metrics."""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def run(binary, args, timeout=90):
    p = subprocess.run([str(binary), *args], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, check=False)
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode} for {args}:\n{p.stdout}\n{p.stderr}")
    return p.stdout

def verify(label, condition):
    if not condition:
        raise AssertionError(label)
    print(f"PASS: {label}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rudy", default="build/Release/rudy.exe")
    ap.add_argument("--model", default="models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    ap.add_argument("--run-real", action="store_true")
    ap.add_argument("--kv-cache-q8", action="store_true",
                    help="verify Q8 KV cache generation and reduced native checkpoint size")
    ap.add_argument("--pressure-migration", action="store_true",
                    help="test NVML VRAM-threshold mid-generation CPU fallback")
    ap.add_argument("--token-migration", action="store_true",
                    help="test KV state-preserving GPU/CPU migration inside one decode")
    ap.add_argument("--adaptive-passes", action="store_true",
                    help="verify real native model rebalance between benchmark passes")
    ap.add_argument("--cuda-tiered", action="store_true",
                    help="run a real native CUDA + CPU-mmap hybrid GGUF inference")
    ap.add_argument("--windows-job", action="store_true",
                    help="exercise hard Windows memory limits via Job Objects")
    a = ap.parse_args()
    binary = (ROOT / a.rudy).resolve()
    model = (ROOT / a.model).resolve()
    if not binary.is_file() or not model.is_file():
        sys.exit("Missing Rudy executable or GGUF model")
    low = run(binary, ["model", "plan", str(model), "--ram", "0.7", "--vram", "0"])
    verify("RAM-aware context shrink", "Context            : 256 tokens" in low)
    verify("RAM over-budget warning", "EXCEEDS RAM budget" in low)
    verify("no GPU on zero VRAM", bool(re.search(r"GPU layer estimate\s*:\s*0 /", low)))
    override = run(binary, ["model", "plan", str(model), "--ram", "0.7",
                            "--vram", "0", "--ctx", "1024"])
    verify("user context override", "Context            : 1024 tokens (specified)" in override)
    auto = run(binary, ["model", "plan", str(model), "--ctx", "auto"])
    verify("auto context planning", "RAM-aware recommendation" in auto)
    if a.run_real:
        actual = run(binary, ["run-model", str(model), "--prompt",
                              "What is 2+2? Answer with one digit.",
                              "--max-tokens", "8"], timeout=120)
        verify("real inference", "Generated Tokens" in actual)
        verify("auto context runtime", "RAM-aware automatic" in actual)
        verify("OS process memory", "Peak process RSS" in actual)
        print(actual)
    if a.cuda_tiered:
        cuda = ROOT / "build/llama-edge-cuda-ninja/bin/llama.dll"
        if not cuda.is_file():
            raise RuntimeError("Matching native CUDA DLL missing; run build_llama_edge_cuda.cmd")
        env = dict(__import__("os").environ)
        env["RUDY_LLAMA_DLL"] = str(cuda)
        proc = subprocess.run([str(binary), "run-model", str(model),
                               "--tiered", "--ram-budget", "2",
                               "--vram-budget", "1.2", "--ctx", "1024",
                               "--max-tokens", "16",
                               "--prompt", "What is 2+2? Answer with one digit."],
                              cwd=ROOT, env=env, capture_output=True, text=True,
                              timeout=120, check=False)
        actual = proc.stdout + proc.stderr
        verify("native CUDA tiered inference succeeds", proc.returncode == 0 and
               "Generated Tokens" in actual)
        match = re.search(r"GPU layer budget\s*:\s*(\d+) / (\d+)", actual)
        verify("hybrid offload budget (some but not all layers)",
               bool(match and 0 < int(match.group(1)) < int(match.group(2))))
        verify("native GPU memory probe at end", "VRAM free end" in actual)
        print(actual)
    if a.adaptive_passes:
        cuda = ROOT / "build/llama-edge-cuda-ninja/bin/llama.dll"
        if not cuda.is_file():
            raise RuntimeError("Matching CUDA backend not built")
        env = dict(__import__("os").environ)
        env["RUDY_LLAMA_DLL"] = str(cuda)
        args=[str(binary), "model", "bench", str(model),
              "--tiered", "--adapt-tiers", "--vram-budget", "1.2",
              "--next-pass-vram", "0", "--ctx", "512", "--max-tokens", "8",
              "--iterations", "2", "--prompt", "What is 2+2? Answer with one digit."]
        result = subprocess.run(args,cwd=ROOT,env=env,capture_output=True,
                                text=True,encoding="utf-8",errors="replace",timeout=180)
        out = result.stdout+"\n"+result.stderr
        match = re.search(r"adaptive pass 2: GPU layers (\d+) -> (\d+)", out)
        verify("adaptive reload: GPU -> CPU within one process",
               result.returncode == 0 and match and int(match.group(1)) > 0
               and int(match.group(2)) == 0)
        verify("adaptive passes both decoded", "Measured Passes  : 2" in out
               and "Generated Tokens" in out)
        verify("model reload measured as overhead", "Rebalance Time" in out)
        print("Adaptive pass transitions:", match.group(0))
        # Check the reverse direction: release CPU-mapped model and promote
        # layer weights to the GPU between independent inference passes.
        reverse_args = list(args)
        reverse_args[reverse_args.index("--vram-budget")+1] = "0"
        reverse_args[reverse_args.index("--next-pass-vram")+1] = "1.2"
        reverse = subprocess.run(reverse_args,cwd=ROOT,env=env,capture_output=True,
                                 text=True,encoding="utf-8",errors="replace",timeout=180)
        reverse_text = reverse.stdout+"\n"+reverse.stderr
        up = re.search(r"adaptive pass 2: GPU layers (\d+) -> (\d+)", reverse_text)
        verify("adaptive reload: CPU -> GPU within one process",
               reverse.returncode == 0 and up and int(up.group(1)) == 0 and
               int(up.group(2)) > 0)
        print("Reverse pass transitions:", up.group(0))
    if a.token_migration:
        cuda = ROOT / "build/llama-edge-cuda-ninja/bin/llama.dll"
        if not cuda.is_file():
            raise RuntimeError("Missing ABI-matched CUDA backend")
        env = dict(__import__("os").environ)
        env["RUDY_LLAMA_DLL"] = str(cuda)
        for first, second in (("12", "0"), ("0", "12")):
            result = subprocess.run(
                [str(binary), "run-model", str(model), "--tiered",
                 "--gpu-layers", first, "--migrate-at-token", "1",
                 "--migrate-to-gpu-layers", second, "--ctx", "512",
                 "--max-tokens", "12", "--prompt",
                 "Why is clean drinking water important?"],
                cwd=ROOT, env=env, capture_output=True, text=True,
                timeout=90, encoding="utf-8", errors="replace", check=False)
            log = result.stdout + "\n" + result.stderr
            verify(f"token-boundary native migration {first} -> {second}",
                   result.returncode == 0 and
                   f"GPU layers {first} -> {second}" in log and
                   "Decoder state restore failed" not in log and
                   "Generated Tokens : 12" in log and
                   "COMPLETED DIRECTLY" in log)
    if a.pressure_migration:
        cuda = ROOT / "build/llama-edge-cuda-ninja/bin/llama.dll"
        if not cuda.is_file():
            raise RuntimeError("Missing ABI-matched CUDA backend")
        env = dict(__import__("os").environ)
        env["RUDY_LLAMA_DLL"] = str(cuda)
        args = [str(binary), "run-model", str(model), "--tiered",
                "--gpu-layers", "12", "--migrate-vram-pressure-mib", "8192",
                "--ctx", "512", "--max-tokens", "12",
                "--prompt", "Why is clean drinking water important?"]
        under = subprocess.run(args,cwd=ROOT,env=env,capture_output=True,
                               text=True,encoding="utf-8",errors="replace",
                               timeout=90)
        output = under.stdout + "\n" + under.stderr
        verify("pressure-triggered KV-preserving CPU fallback",
               under.returncode == 0 and
               "Real NVML free VRAM" in output and
               "GPU layers 12 -> 0" in output and
               "Generated Tokens : 12" in output)
        # A 1-MiB floor is far below measured VRAM; no migration expected.
        args[args.index("--migrate-vram-pressure-mib") + 1] = "1"
        healthy = subprocess.run(args,cwd=ROOT,env=env,capture_output=True,
                                 text=True,encoding="utf-8",errors="replace",
                                 timeout=90)
        healthy_output = healthy.stdout + "\n" + healthy.stderr
        verify("no needless migration when above threshold",
               healthy.returncode == 0 and
               "Generated Tokens : 12" in healthy_output and
               "token-boundary state restored" not in healthy_output)
    if a.kv_cache_q8:
        cuda = ROOT / "build/llama-edge-cuda-ninja/bin/llama.dll"
        if not cuda.is_file():
            raise RuntimeError("Missing ABI-matched CUDA backend")
        env = dict(__import__("os").environ)
        env["RUDY_LLAMA_DLL"] = str(cuda)
        sizes = {}
        for precision in ("f16", "q8_0"):
            cmd = [str(binary), "run-model", str(model),
                   "--tiered", "--gpu-layers", "12",
                   "--migrate-at-token", "1", "--migrate-to-gpu-layers", "0",
                   "--kv-cache", precision, "--ctx", "512", "--max-tokens", "8",
                   "--prompt", "Why is water important?"]
            trial = subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,
                                   text=True,timeout=90,encoding="utf-8",
                                   errors="replace",check=False)
            output = trial.stdout + "\n" + trial.stderr
            size = re.search(r"token migration: saved (\d+) bytes", output)
            verify(f"{precision} KV real inference plus restored state",
                   trial.returncode == 0 and size and
                   "GPU layers 12 -> 0" in output and
                   "Generated Tokens : 8" in output)
            sizes[precision] = int(size.group(1))
        verify("quantized KV checkpoint smaller than F16",
               sizes["q8_0"] > 0 and sizes["q8_0"] < sizes["f16"])
        print("State checkpoint bytes by KV type:", sizes)
    if a.windows_job:
        if sys.platform != "win32":
            raise RuntimeError("--windows-job is only supported on Windows")
        harness = ROOT / "tools/dev/verify_edge_job_limit.py"
        success = subprocess.run([sys.executable, str(harness),
                                  "--limit-mib", "768"],
                                 cwd=ROOT, capture_output=True, text=True)
        verify("hard OS 768 MiB process cap with real inference",
               success.returncode == 0 and
               "OS memory ceiling=768 MiB" in success.stdout)
        refusal = subprocess.run([sys.executable, str(harness),
                                  "--limit-mib", "128"],
                                 cwd=ROOT, capture_output=True, text=True)
        verify("hard OS 128 MiB limit safely refused, no GGML abort",
               refusal.returncode == 1 and
               "OS memory ceiling=128 MiB" in refusal.stdout and
               "SIGABRT" not in refusal.stdout)
    print("Edge AI smoke tests PASS")

if __name__ == "__main__":
    main()
