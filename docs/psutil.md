# System & Process Telemetry Engine (psutil) in RudyLang

RudyLang includes a native **`psutil`** (process and system utilities) module implemented in ANSI C (C11) that provides low-overhead, real-time telemetry on CPU, memory, disks, network, and running processes across Windows, Linux, and macOS.

---

## ⚡ Key Highlights

* **Zero-Dependency System Telemetry**: Direct native OS system calls (`GetProcessMemoryInfo`, `/proc`, `sysctl`, `mach_vm`) without third-party libraries.
* **Low Overhead (< 0.1% CPU)**: Ideal for high-frequency benchmarking, AI training loops, and server health checks.
* **Integrated Telemetry Visualizers**: ASCII curve plotting for memory profiles and throughput curves.

---

## 📦 API Reference & Guide

### 1. Host Hardware & System Metrics

```python
import psutil

# 1. CPU Metrics
print("Logical CPU Cores:", psutil.cpu_count(logical=True))
print("Physical Cores   :", psutil.cpu_count(logical=False))
print("CPU Utilization  :", psutil.cpu_percent(interval=0.1), "%")

# 2. Virtual Memory (RAM) Metrics
mem = psutil.virtual_memory()
print("Total RAM    :", mem['total'] / (1024 * 1024), "MB")
print("Available RAM:", mem['available'] / (1024 * 1024), "MB")
print("Used RAM     :", mem['used'] / (1024 * 1024), "MB (", mem['percent'], "%)")

# 3. Disk Usage
disk = psutil.disk_usage("/")
print("Disk Total   :", disk['total'] / (1024 * 1024 * 1024), "GB")
print("Disk Free    :", disk['free'] / (1024 * 1024 * 1024), "GB")

# 4. Network I/O Counters
net = psutil.net_io_counters()
print("Bytes Sent   :", net['bytes_sent'])
print("Bytes Recv   :", net['bytes_recv'])
```

---

### 2. Process Inspection (`psutil.Process`)

```python
import psutil

# Inspect current process (PID=None defaults to self)
proc = psutil.Process()

print("Process PID     :", proc.pid)
print("Process Name    :", proc.name())
print("Process Status  :", proc.status())
print("CPU Usage       :", proc.cpu_percent(), "%")

# Memory Consumption
mem_info = proc.memory_info()
print("Working Set(RSS):", mem_info['rss'] / (1024 * 1024), "MB")
print("Virtual Mem(VMS):", mem_info['vms'] / (1024 * 1024), "MB")
print("Memory Percent  :", proc.memory_percent(), "%")
print("Thread Count    :", proc.num_threads())
```

---

### 3. Process Iteration & Management

```python
import psutil

# List all running PIDs
all_pids = psutil.pids()
print("Total running processes:", len(all_pids))

# Iterate through active processes safely
for p in psutil.process_iter(['pid', 'name', 'cpu_percent']):
    if p.info['cpu_percent'] > 20.0:
        print("High CPU Process:", p.info['name'], "| PID:", p.info['pid'], "| CPU:", p.info['cpu_percent'], "%")
```

---

### 4. Integration with AI Benchmark Telemetry

The `psutil` engine powers Rudy's built-in AI benchmarking telemetry curves (e.g. `rudy_test` LLM and LoRA test suites):

```
  === Throughput Across Test Prompts (tokens/sec) ===
  Max: 163000.00000
  |                                *****
  |                           *****.....
  |                 **********..........
  |            *****....................
  | ***********.........................
  +------------------------------------
  Min: 67000.00000 (Steps: 7)

  === Process RAM Allocation Profile (MB) ===
  Max: 11.18359
  |                                *****
  | *******************************.....
  +------------------------------------
  Min: 11.17969 (Steps: 7)
```

---

## 🔗 See Also

* [`gguf.md`](gguf.md) — GGUF on-device LLM inference telemetry.
* [`nn.md`](nn.md) — Neural network training telemetry and visualizers.
* [`profiler.md`](profiler.md) — Opcode execution profiler and hotspot analyzer.
