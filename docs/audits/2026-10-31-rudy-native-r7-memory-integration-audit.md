# Rudy Native Inference Runtime — Phase R7 Tiered Memory & Scheduler Integration Audit

Date: 2026-10-31  
Workspace: `G:\project\rudy-lang`  
Branch: `master`  
Commit HEAD: `06f086ded55a7b3e9f0e00eb71e55ecd1d71f804`  
Parent Plan: [`docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`](file:///G:/project/rudy-lang/docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md)  
Status: **R7 AUDIT & ARCHITECTURAL PREPARATION ONLY (Implementation Gated on R4/R5 Live Decoder)**

---

## 1. Scope & Architectural Mandate

### 1.1 Objective & Role of Phase R7

This audit establishes the comprehensive technical blueprint and integration contract for **Phase R7 (Native Memory Scheduler Integration)** of the Rudy Native Inference Runtime.

Phase R7 addresses the core memory efficiency mandate of RudyLang:
```text
Demonstrate a real model executing inference under a physical host RAM budget
strictly smaller than the fully resident decoded model weights, while producing
bit-for-bit identical greedy tokens compared to unconstrained execution.
```

As mandated by project rules and the master plan:
- **Preparation Only**: Phase R7 runtime implementation **must await** the completion of the live native decoder graph in Phase R4 (BitNet real forward pass) and Phase R5 (KV cache + generation loop). Connecting memory eviction and prefetch hooks to a non-existent or mock decoder loop is strictly prohibited.
- **Strict Scope Boundary**: This task does not modify runtime source code, build scripts, tests, or existing plans. Work is strictly confined to this single audit document: [`docs/audits/2026-10-31-rudy-native-r7-memory-integration-audit.md`](file:///G:/project/rudy-lang/docs/audits/2026-10-31-rudy-native-r7-memory-integration-audit.md).
- **Anti-Fake Benchmark Standard**: No false claims of multi-tier parity, 32B/70B model certification, or synthetic throughput numbers are permitted. Prior milestones verified only an offline, file-backed layer-cache probe ([`docs/audits/2026-10-30-rudy-real-0.5b-layer-cache-verification.md`](file:///G:/project/rudy-lang/docs/audits/2026-10-30-rudy-real-0.5b-layer-cache-verification.md)); live runtime tensor eviction during token decode remains **NOT CERTIFIED**.

### 1.2 Git State & Concurrency Verification

Inspection of local git status verifies that the working tree is positioned at expected commit HEAD `06f086d` (`feat(ai): native GGUF BitNet tokenizer and detokenizer (R2)`):
```text
HEAD: 06f086ded55a7b3e9f0e00eb71e55ecd1d71f804
Unstaged modification (preserved intact): src/stdlib/builtin_stdlib_io.c
Untracked master plan (preserved intact): docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md
```
No git resets, clean operations, worktrees, branches, commits, or pushes were executed, preserving the workspace for concurrent agents.

---

## 2. Host Hardware Profile

Captured via Windows CIM telemetry:

| Subsystem | Specification |
|---|---|
| **CPU** | AMD Ryzen 7 6800H with Radeon Graphics (8 physical cores, 16 logical threads, base 3.20 GHz, max boost 4.70 GHz) |
| **Host RAM** | 32.00 GB Physical DDR5 RAM |
| **GPU (Discrete)** | NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB GDDR6 VRAM, Driver 572.16, CUDA Compute Capability 8.6) |
| **OS** | Microsoft Windows 11 Pro 64-bit |

---

## 3. Deep Technical Audit of Existing Rudy Memory & Scheduling Modules

Rudy already contains an extensive foundation for tiered memory and residency management located in [`src/ai/`](file:///G:/project/rudy-lang/src/ai/) and [`include/`](file:///G:/project/rudy-lang/include/). Each module was analyzed line-by-line to evaluate its readiness for native decoder integration.

### 3.1 Tier Budget Accounting

- **Header**: [`include/rudy_tier_budget.h`](file:///G:/project/rudy-lang/include/rudy_tier_budget.h#L1-L29)
- **Source**: [`src/ai/rudy_tier_budget.c`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L1-L39)

#### Design & Capabilities
- Defines three hierarchical memory tiers via [`RudyTier`](file:///G:/project/rudy-lang/include/rudy_tier_budget.h#L9):
  - `RUDY_TIER_VRAM = 0`
  - `RUDY_TIER_RAM  = 1`
  - `RUDY_TIER_DISK = 2`
  - `RUDY_TIER_COUNT = 3`
- Maintains tier limits and used byte counters via [`RudyTierBudget`](file:///G:/project/rudy-lang/include/rudy_tier_budget.h#L10-L13):
  ```c
  typedef struct RudyTierBudget {
      uint64_t limit[RUDY_TIER_COUNT];
      uint64_t used[RUDY_TIER_COUNT];
  } RudyTierBudget;
  ```
- Functions provided:
  - [`rudy_tier_budget_init`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L4-L8)
  - [`rudy_tier_reserve`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L9-L14)
  - [`rudy_tier_release`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L15-L19)
  - [`rudy_tensor_register`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L20-L24)
  - [`rudy_tensor_move`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L25-L34)
  - [`rudy_tensor_unregister`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L35-L39)

#### Critical Invariant: Reservation Before Release
In [`rudy_tensor_move`](file:///G:/project/rudy-lang/src/ai/rudy_tier_budget.c#L29-L31):
```c
/* Reserve destination BEFORE releasing source. Failure leaves source untouched. */
if (!rudy_tier_reserve(budget, destination, entry->bytes)) return 0;
rudy_tier_release(budget, entry->tier, entry->bytes);
entry->tier = destination;
return 1;
```
If destination tier capacity is exhausted, the reservation fails immediately, leaving the tensor registered in its current source tier with zero accounting drift.

#### Limitations
[`RudyTierBudget`](file:///G:/project/rudy-lang/include/rudy_tier_budget.h#L10) is **purely an accounting ledger**. It performs no physical allocation, DMA transfer, or operating system memory commitment.

---

### 3.2 Tensor Residency Registry & State Lifecycle

- **Header**: [`include/rudy_tensor_residency.h`](file:///G:/project/rudy-lang/include/rudy_tensor_residency.h#L1-L117)
- **Source**: [`src/ai/rudy_tensor_residency.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L1-L464)

#### Design & Capabilities
- Manages an array of tensor metadata records via [`RudyTensorRecord`](file:///G:/project/rudy-lang/include/rudy_tensor_residency.h#L14-L29):
  - `tensor_id`: 64-bit unique hash identifier.
  - `content_hash`: 64-bit FNV-1a checksum ([`rudy_tensor_hash64`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L116-L125)).
  - `content_sha256`: 32-byte cryptographic digest for cold page validation.
  - `bytes`: Exact byte length or storage span.
  - `generation`: 64-bit monotonically increasing version tag, incremented on every committed transfer.
  - `last_touch`: Monotonic clock tick for LRU victim selection.
  - `owner_tokens[8]`: Array of up to 8 active reader tokens ([`RUDY_RESIDENCY_MAX_OWNER_TOKENS`](file:///G:/project/rudy-lang/include/rudy_tensor_residency.h#L12)).
  - `owner_count`: Total active owner references.
  - `pin_count`: Explicit pinning counter preventing eviction.
  - `inflight_count`: Counter of ongoing asynchronous I/O operations.
  - `tier`: Current tier residency (`VRAM`, `RAM`, or `DISK`).
  - `present`: Allocation slot validity flag.
- Thread safety is implemented via an internal platform-abstracted mutex ([`CRITICAL_SECTION`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L8) on Windows, `pthread_mutex_t` on POSIX) inside [`RudyResidencyManager`](file:///G:/project/rudy-lang/include/rudy_tensor_residency.h#L31-L38).

#### Eviction Safety & In-Flight Protection
In [`move_unlocked`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L92-L114) and [`rudy_residency_pick_evictable`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L430-L442):
```c
if (!r->present || r->tier != tier || r->owner_count || r->pin_count || r->inflight_count) continue;
```
A tensor **cannot be evicted, moved, or unregistered** if:
1. `pin_count > 0` (pinned by compute kernels);
2. `owner_count > 0` (leased by active reader tokens);
3. `inflight_count > 0` (currently participating in an asynchronous DMA or disk copy).

#### Snapshot Semantics
Concurrent readers obtain thread-safe copies via [`rudy_residency_snapshot`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L155-L167), preventing caller locks from starving eviction workers.

---

### 3.3 Bounded Transfer Queue & Asynchronous Worker Pool

- **Headers**: [`include/rudy_tensor_transfer.h`](file:///G:/project/rudy-lang/include/rudy_tensor_transfer.h#L1-L112), [`include/rudy_tensor_worker_pool.h`](file:///G:/project/rudy-lang/include/rudy_tensor_worker_pool.h#L1-L45)
- **Sources**: [`src/ai/rudy_tensor_transfer.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_transfer.c#L1-L323), [`src/ai/rudy_tensor_worker_pool.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_worker_pool.c#L1-L326)

#### Bounded Queue Invariants
The transfer queue enforces two strict backpressure constraints ([`rudy_transfer_enqueue`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_transfer.c#L140-L151)):
1. **Slot Capacity**: Rejects enqueuing if all job slots in [`RudyTransferJob`](file:///G:/project/rudy-lang/include/rudy_tensor_transfer.h#L38-L54) are occupied.
2. **Byte Budget**:
   ```c
   if (record.bytes > queue->max_outstanding_bytes ||
       queue->outstanding_bytes > queue->max_outstanding_bytes - record.bytes) {
       queue_unlock(queue);
       return 0;
   }
   ```
   No transfer can be scheduled if it would cause total in-flight bytes to exceed `max_outstanding_bytes`.

#### Asynchronous Transfer Pipeline
Execution in [`rudy_transfer_run_next`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_transfer.c#L228-L306) executes a verified four-phase sequence:
1. **Job Selection**: Pulls the highest priority job (with FIFO sequence tie-breaking).
2. **Residency Lock & I/O Mark**: Verifies `generation` and calls [`rudy_residency_begin_io`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L350-L361) to increment `inflight_count`.
3. **Execution with Cancellation Polling**: Calls `copy_fn` while periodically checking [`should_cancel_job`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_transfer.c#L88-L95).
4. **Verification & Atomic Commit**: Calls `verify_fn` (e.g. SHA-256 verification). If successful, calls [`rudy_residency_commit_transfer`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L399-L413) to atomically update tier and increment `generation`. If failed or cancelled, calls [`rudy_residency_abort_transfer`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L415-L428) to decrement `inflight_count` and rollback accounting.

---

### 3.4 Hardware & Storage Adapters

- **Mmap Adapter**: [`include/rudy_tensor_mmap_adapter.h`](file:///G:/project/rudy-lang/include/rudy_tensor_mmap_adapter.h), [`src/ai/rudy_tensor_mmap_adapter.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_mmap_adapter.c)
  - Direct file memory mapping (`CreateFileMappingW` / `MapViewOfFile` on Windows; `mmap` on POSIX).
  - OS page cache hints via [`PrefetchVirtualMemory`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_mmap_adapter.c) on Windows and `posix_madvise(MADV_WILLNEED)` on POSIX.
- **File Adapter**: [`include/rudy_tensor_file_adapter.h`](file:///G:/project/rudy-lang/include/rudy_tensor_file_adapter.h), [`src/ai/rudy_tensor_file_adapter.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_file_adapter.c)
  - Chunked file reading ([`rudy_transfer_copy_file_to_memory`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_file_adapter.c#L18)) with cooperative cancellation polling between chunks.
  - Cryptographic verification ([`rudy_transfer_verify_memory_sha256`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_file_adapter.c#L65)).
- **CUDA Adapter**: [`include/rudy_tensor_cuda_adapter.h`](file:///G:/project/rudy-lang/include/rudy_tensor_cuda_adapter.h), [`src/ai/rudy_tensor_cuda_adapter.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_cuda_adapter.c)
  - Device memory allocation ([`rudy_cuda_buffer_alloc`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_cuda_adapter.c#L35)).
  - Host-to-Device and Device-to-Host transfer kernels ([`rudy_transfer_copy_memory_to_cuda`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_cuda_adapter.c#L55)).
  - Verification via loopback D2H digest check ([`rudy_transfer_verify_cuda_sha256`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_cuda_adapter.c#L115)).

---

### 3.5 Layer Cache & Sequential Scheduler

- **Headers**: [`include/rudy_llama_layer_cache.h`](file:///G:/project/rudy-lang/include/rudy_llama_layer_cache.h), [`include/rudy_llama_layer_scheduler.h`](file:///G:/project/rudy-lang/include/rudy_llama_layer_scheduler.h), [`include/rudy_llama_prefetch_planner.h`](file:///G:/project/rudy-lang/include/rudy_llama_prefetch_planner.h), [`include/rudy_llama_scheduler_bridge.h`](file:///G:/project/rudy-lang/include/rudy_llama_scheduler_bridge.h)
- **Sources**: [`src/ai/rudy_llama_layer_cache.c`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_cache.c), [`src/ai/rudy_llama_layer_scheduler.c`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_scheduler.c), [`src/ai/rudy_llama_prefetch_planner.c`](file:///G:/project/rudy-lang/src/ai/rudy_llama_prefetch_planner.c), [`src/ai/rudy_llama_scheduler_bridge.c`](file:///G:/project/rudy-lang/src/ai/rudy_llama_scheduler_bridge.c)

#### Sequential Advance Protocol
The advance logic in [`rudy_llama_layer_scheduler_advance`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_scheduler.c#L106-L175) establishes the standard three-step pipelining sequence:
1. **Unpin Previous Layer**: Calls [`set_layer_pin(cache, active_layer, 0)`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_scheduler.c#L6-L43).
2. **Evict Outside Sliding Window**: Calls [`evict_outside_window`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_scheduler.c#L45-L62), evicting all layers not in `[current_layer, current_layer + lookahead_layers]`.
3. **Prefetch & Pin Current Layer**: Prefetches missing layers in the window via [`rudy_llama_layer_cache_prefetch`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_cache.c#L164-L286) and pins `current_layer`.

#### Historical Verification Evidence
This pipeline was validated in [`tools/dev/rudy_layer_cache_probe.c`](file:///G:/project/rudy-lang/tools/dev/rudy_layer_cache_probe.c) on `models/qwen2.5-0.5b-instruct-q4_k_m.gguf` ([`docs/audits/2026-10-30-rudy-real-0.5b-layer-cache-verification.md`](file:///G:/project/rudy-lang/docs/audits/2026-10-30-rudy-real-0.5b-layer-cache-verification.md)):
- 4 MiB budget: 8 tensors cached (3.78 MiB), 48.867 ms prefetch, verified & evicted.
- 8 MiB budget: 11 tensors cached (7.88 MiB), 52.779 ms prefetch, verified & evicted.
- 64 MiB budget: 12 tensors cached (10.88 MiB), 67.196 ms prefetch, verified & evicted.

---

### 3.6 Committed Native Runtime Baseline (R0 – R2)

- **Headers**: [`include/rudy/ai/native/model.h`](file:///G:/project/rudy/ai/native/model.h), [`include/rudy/ai/native/tensor.h`](file:///G:/project/rudy/ai/native/tensor.h), [`include/rudy/ai/native/tokenizer.h`](file:///G:/project/rudy/ai/native/tokenizer.h)
- **Sources**: [`src/ai/native/model.c`](file:///G:/project/rudy-lang/src/ai/native/model.c), [`src/ai/native/tensor.c`](file:///G:/project/rudy-lang/src/ai/native/tensor.c), [`src/ai/native/tokenizer.c`](file:///G:/project/rudy-lang/src/ai/native/tokenizer.c)

In commits `49ed2d5` (R0+R1) and `06f086d` (R2), the first-party native engine introduced:
1. [`RudyNativeTensorRegistry`](file:///G:/project/rudy-lang/include/rudy/ai/native/tensor.h#L56-L64): Checked immutable GGUF tensor catalog loaded fail-closed directly from disk headers.
2. [`RudyNativeTensorView`](file:///G:/project/rudy-lang/include/rudy/ai/native/tensor.h#L67-L72): Direct bounds-checked pointer view into a mapped memory region.
3. [`RudyNativeModelBinding`](file:///G:/project/rudy-lang/include/rudy/ai/native/model.h#L13-L33): Real tensor binding for `token_embd.weight`, `output.weight`, and `output_norm.weight`, eliminating synthetic weights.
4. [`RudyNativeTokenizer`](file:///G:/project/rudy-lang/include/rudy/ai/native/tokenizer.h#L83-L96): Certified BPE tokenizer/detokenizer achieving 100% exact token ID parity on BitNet b1.58.

---

## 4. Gap Analysis: Existing Code vs. Phase R7 Native Runtime Requirements

The following matrix identifies the concrete differences between the legacy bridge implementation and the required R7 native runtime architecture:

| Architectural Dimension | Existing Rudy Implementation (`src/ai/rudy_llama_*`) | Phase R7 Native Runtime Target (`src/ai/native/`) | Severity & Architectural Gap |
|---|---|---|---|
| **Weight Source** | File-backed cache loaded via [`rudy_llama_scheduler_bridge_create_gguf`](file:///G:/project/rudy-lang/src/ai/rudy_llama_scheduler_bridge.c#L155) | Immutable GGUF disk source mapped through [`RudyNativeTensorRegistry`](file:///G:/project/rudy-lang/include/rudy/ai/native/tensor.h#L56) | **Medium**: Need adapter connecting `RudyNativeTensorDesc` to `RudyTensorRecord`. |
| **Tensor Handle Resolution** | Static memory address `base_ptr + file_offset` in [`RudyNativeTensorView`](file:///G:/project/rudy-lang/src/ai/native/tensor.c#L372) | Dynamic, residency-aware [`RudyNativeTensorHandle`](#51-dynamic-native-tensor-handle-abstraction) resolving to RAM/VRAM buffer or faulting | **High**: In R1, views point directly into mmap. In R7, layer weights are transient buffers managed by the cache. |
| **Execution Ownership** | External probe ([`rudy_layer_cache_probe.c`](file:///G:/project/rudy-lang/tools/dev/rudy_layer_cache_probe.c)) or legacy llama C ABI | Live Native Decoder Loop (Phases R4/R5) owns layer boundaries | **High**: Memory scheduling must be driven directly by the forward pass graph, not an external probe. |
| **Layer Pin / Unpin Trigger** | Step advance in [`rudy_llama_layer_scheduler_advance`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_scheduler.c#L106) | Native Decoder execution events (`on_layer_enter`, `on_layer_exit`) | **Critical**: The decoder must explicitly lock the active layer and release finished layers. |
| **Memory Budget Scope** | Isolated `max_ram_bytes` for model weights only | Unified hard budget covering model weights, activation scratchpads, and KV cache | **High**: Eviction must account for KV cache growth as sequence length increases. |
| **Prefetch / Compute Overlap** | Synchronous wait via [`rudy_transfer_worker_pool_wait_idle`](file:///G:/project/rudy-lang/src/ai/rudy_llama_layer_cache.c#L258) | Non-blocking asynchronous prefetch of layer $i + K$ overlapping compute of layer $i$ | **Medium**: Workers must run concurrently with AVX2 GEMV without CPU core thrashing. |
| **Async Cancellation** | Primitive cooperative cancel in transfer jobs | Full pipeline cancellation on user interrupt, EOS, or context reset | **Medium**: Need graceful decoder interrupt that instantly drains prefetch queue. |
| **Verification Overhead** | Full SHA-256 computation on every prefetch into RAM | SHA-256 on cold page loads; zero-overhead generational lookup on cached hits | **Low**: Hash check should be cached once verified to avoid stalling hot loops. |

---

## 5. Deep Technical Specification: Native Decoder Integration Points

To transition from the offline probe to a production native runtime, the memory scheduler must integrate with the future R4/R5 native decoder across seven specific technical contracts:

```text
+---------------------------------------------------------------------------------------+
|                              Rudy Native Decoder Context                              |
|                                (Phases R4 / R5 / R6)                                  |
+-------------------------------------------+-------------------------------------------+
                                            |
                         Layer Enter Event  |  Layer Exit Event
                                            v
+---------------------------------------------------------------------------------------+
|                           R7 Layer Residency Coordinator                              |
|                                                                                       |
|  - Active Layer Pinning       - Sequential Lookahead (K=1..2)  - Stale Layer Eviction |
|  - Reservation Before Release - Stale Generation Invalidation  - Budget Enforcement   |
+---------------------+-------------------------------------+---------------------------+
                      |                                     |
                      v                                     v
       +-------------------------------+     +-------------------------------+
       |     RudyResidencyManager      |     |      RudyTransferQueue        |
       |  - RudyTierBudget (RAM/VRAM)  |     |  - Max Outstanding Bytes      |
       |  - RudyTensorRecord metadata  |     |  - Worker Thread Pool         |
       |  - Owner Tokens & Pin Counts  |     |  - Cooperative Cancellation   |
       +-------------------------------+     +-------------------------------+
                      |                                     |
                      +------------------+------------------+
                                         |
                                         v
                      +-------------------------------------+
                      | Hardware / Storage Adapters         |
                      |  - Immutable GGUF Mmap Source       |
                      |  - Bounded RAM Buffer Cache         |
                      |  - Optional CUDA VRAM Mirror        |
                      +-------------------------------------+
```

### 5.1 Dynamic Native Tensor Handle Abstraction

In R1 ([`include/rudy/ai/native/tensor.h`](file:///G:/project/rudy-lang/include/rudy/ai/native/tensor.h#L67-L72)), [`RudyNativeTensorView`](file:///G:/project/rudy-lang/include/rudy/ai/native/tensor.h#L67) assumed a fixed address in virtual memory:
```c
typedef struct RudyNativeTensorView {
    const RudyNativeTensorDesc* desc;
    const void* data_ptr;     // Direct pointer into mmap or buffer
    size_t byte_length;
    bool is_valid;
} RudyNativeTensorView;
```
In R7, weights for layer $i$ may reside in RAM, VRAM, or remain unmapped on disk. Access must be managed via a dynamic lease handle:

```c
typedef struct RudyNativeTensorHandle {
    uint64_t tensor_id;
    uint64_t generation;
    RudyTier tier;
    const void* data_ptr;
    size_t byte_length;
    uint64_t owner_token;
    bool is_pinned;
} RudyNativeTensorHandle;
```

#### Acquisition Protocol
1. Before computing layer $i$, the decoder calls `rudy_native_tensor_acquire(manager, tensor_id, &handle)`.
2. The residency manager increments `pin_count` (or registers `owner_token`), marks `last_touch = clock`, and resolves `data_ptr` to the active RAM buffer.
3. If the tensor is not RAM-resident, the acquisition function blocks on the worker pool or returns `RUDY_STATUS_PAGE_FAULT` to trigger synchronous demand paging.

#### Release Protocol
1. Upon completing layer $i$, the decoder calls `rudy_native_tensor_release(manager, &handle)`.
2. The manager decrements `pin_count` (or clears `owner_token`).
3. The handle is zeroed to prevent dangling pointer access.

---

### 5.2 Sequential Decoder Layer Lifecycle & Event Hooks

Transformer execution exhibits distinct access characteristics between prefill and decode:

```text
Prefill Phase (Prompt Processing):
- Sequence length S > 1.
- Matrix-Matrix multiplication (GEMM).
- Layer execution duration: 10 ms – 100 ms.
- Plenty of compute time available to hide storage prefetch latency.

Decode Phase (Autoregressive Generation):
- Sequence length S = 1.
- Matrix-Vector multiplication (GEMV).
- Layer execution duration: 0.1 ms – 2.0 ms.
- Prefetch lookahead must be tightly synchronized (lookahead K = 1 or K = 2)
  to avoid thread pool queue starvation and worker overhead.
```

#### Hook Signatures for Native Decoder Graph
```c
/* Called immediately before entering layer computation */
int rudy_native_layer_enter(RudyNativeDecoderContext* ctx, int32_t layer_idx);

/* Called during layer computation to schedule upcoming layers asynchronously */
int rudy_native_layer_prefetch_lookahead(RudyNativeDecoderContext* ctx, int32_t current_layer, int lookahead);

/* Called immediately after completing layer computation */
int rudy_native_layer_exit(RudyNativeDecoderContext* ctx, int32_t layer_idx);
```

#### State Transition on Layer Advance
1. **On `rudy_native_layer_enter(ctx, i)`**:
   - Verify all tensors for layer $i$ (`blk.i.attn_q.weight`, `blk.i.ffn_down.weight`, etc.) are in `RUDY_TIER_RAM` (or VRAM).
   - Pin all tensors in layer $i$ (`pin_count++`).
   - Bind tensor memory pointers to operator inputs.
2. **On `rudy_native_layer_prefetch_lookahead(ctx, i, K)`**:
   - For layers $j \in [i + 1, \min(i + K, L - 1)]$:
     - Check if layer $j$ is already resident.
     - If not resident, submit asynchronous copy jobs to [`RudyTransferQueue`](file:///G:/project/rudy-lang/include/rudy_tensor_transfer.h#L56) with priority $100 - (j - i)$.
     - Wake worker threads via [`rudy_transfer_worker_pool_notify`](file:///G:/project/rudy-lang/include/rudy_tensor_worker_pool.h#L24).
3. **On `rudy_native_layer_exit(ctx, i)`**:
   - Unpin all tensors in layer $i$ (`pin_count--`).
   - If memory pressure exists (`used[RAM] + next_alloc > limit[RAM]`), trigger eviction of completed layers $0 \dots i - 1$ back to `RUDY_TIER_DISK`.

---

### 5.3 Lock Ordering Hierarchy & Deadlock Prevention

Rudy's tiered execution runtime involves four distinct synchronization primitives across different modules. To mathematically guarantee freedom from deadlock, locks **MUST** be acquired strictly in descending order of the hierarchy and released in reverse order:

```text
+--------------------------------------------------------------------+
| Level 1: RudyNativeDecoderContext.lock                             |
|          Protects decoder state, KV cache bounds, active layer idx |
+---------------------------------+----------------------------------+
                                  |
                                  v
+--------------------------------------------------------------------+
| Level 2: RudyTransferQueue.lock                                    |
|          Protects job slots, queue statistics, outstanding bytes   |
+---------------------------------+----------------------------------+
                                  |
                                  v
+--------------------------------------------------------------------+
| Level 3: RudyResidencyManager.lock                                 |
|          Protects tier budgets, tensor records, pin counts         |
+---------------------------------+----------------------------------+
                                  |
                                  v
+--------------------------------------------------------------------+
| Level 4: RudyWorkerRuntime.lock                                    |
|          Protects thread pool wake / idle condition variables      |
+--------------------------------------------------------------------+
```

#### Invariant Rules
1. **Never Call Inverted**: A thread holding `ResidencyManager.lock` (Level 3) must **never** attempt to acquire `TransferQueue.lock` (Level 2) or `DecoderContext.lock` (Level 1).
2. **Snapshot Before Enqueue**: In existing code ([`src/ai/rudy_tensor_transfer.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_transfer.c#L136-L139)), [`rudy_residency_snapshot`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L155) acquires and releases Level 3 *before* Level 2 (`queue_lock`) is acquired. This pattern must be preserved across all R7 integration code.
3. **Short Critical Sections**: No I/O, hashing, or memory allocation may occur while holding Level 2 or Level 3 locks. Memory allocation must occur prior to lock acquisition, and SHA-256 verification must occur on local thread-owned buffers.

---

### 5.4 Reservation-Before-Release & Out-of-Memory Defense

To prevent runaway memory consumption or partial allocation corruption under strict RAM limits (e.g. 64 MiB), memory migration must adhere to a strict two-phase commit protocol:

```text
Phase 1: Reserve Accounting Budget
         rudy_tier_reserve(budget, RUDY_TIER_RAM, tensor_bytes)
         |
         +--> [FAILED: Budget Exhausted]
         |    Trigger LRU eviction of unpinned, non-inflight layers.
         |    Retry reservation.
         |    If still failed -> ABORT transfer, leave source intact.
         |
         +--> [SUCCESS] Proceed to Phase 2.

Phase 2: Allocate Physical Memory
         buffer = malloc(tensor_bytes)
         |
         +--> [FAILED: OS OOM]
         |    rudy_tier_release(budget, RUDY_TIER_RAM, tensor_bytes)
         |    ABORT transfer, report memory error.
         |
         +--> [SUCCESS] Proceed to Phase 3.

Phase 3: Asynchronous Transfer & Verification
         Copy data from GGUF storage span into buffer.
         Compute SHA-256 digest on destination buffer.
         |
         +--> [FAILED: Corrupted / Short Read]
         |    free(buffer)
         |    rudy_tier_release(budget, RUDY_TIER_RAM, tensor_bytes)
         |    rudy_residency_abort_transfer(...)
         |    ABORT transfer.
         |
         +--> [SUCCESS] Proceed to Phase 4.

Phase 4: Commit Residency & Release Source
         rudy_residency_commit_transfer(...)
         rudy_tier_release(budget, RUDY_TIER_DISK, tensor_bytes)
         Increment tensor generation counter.
```

---

### 5.5 Stale Handle Prevention & In-Flight Pinning

A primary failure mode in tiered model execution is **use-after-free**: background eviction frees a layer's RAM buffer while a vector math kernel is reading it on another core.

Rudy eliminates this class of defects through three interlocking mechanisms:

1. **Generation Counter Validation**:
   - Every tensor record maintains a 64-bit `generation` ([`include/rudy_tensor_residency.h`](file:///G:/project/rudy-lang/include/rudy_tensor_residency.h#L19)).
   - Any transfer, eviction, or tier migration increments `generation` ([`src/ai/rudy_tensor_residency.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L111)).
   - When a compute kernel references a tensor, it checks `handle->generation == record->generation`. If a mismatch is detected, the kernel fails closed instead of accessing stale memory.
2. **Strict Pin Count Enforcement**:
   - `pin_count` is incremented during `rudy_native_layer_enter`.
   - In [`move_unlocked`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L98) and [`rudy_residency_pick_evictable`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L435), any record with `pin_count > 0` is unconditionally ineligible for eviction.
3. **In-Flight I/O Tagging**:
   - While a background worker is copying data into RAM, [`rudy_residency_begin_io`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L350) sets `inflight_count > 0`.
   - Neither the decoder nor the eviction engine can modify or free this slot until the worker explicitly calls [`rudy_residency_commit_transfer`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L399) or [`rudy_residency_abort_transfer`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_residency.c#L415).

---

### 5.6 Asynchronous Cancellation Mechanics

In interactive serving or CLI execution, generation may terminate abruptly due to:
- User cancellation (SIGINT / Ctrl+C);
- Model emission of `<|end_of_text|>` (EOS);
- Reaching max token limit;
- Context window overflow.

When cancellation occurs, background prefetch workers must not continue consuming memory bandwidth or filling the RAM budget with unneeded layers.

#### Cancellation Flow
1. The decoder marks `ctx->cancelled = 1`.
2. For each pending job in `RudyTransferQueue`:
   - If `state == RUDY_TRANSFER_QUEUED`: instantly transitions to `RUDY_TRANSFER_CANCELLED`, decrements `outstanding_bytes`, and marks slot empty ([`src/ai/rudy_tensor_transfer.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_transfer.c#L198-L204)).
   - If `state == RUDY_TRANSFER_COPYING`: sets `cancel_requested = 1`.
3. Inside the active copy worker ([`src/ai/rudy_tensor_file_adapter.c`](file:///G:/project/rudy-lang/src/ai/rudy_tensor_file_adapter.c#L26-L32)), the chunk loop polls `should_cancel_job(cancel_ctx)`.
4. Upon detecting cancellation between 1 MiB chunks, the worker halts copying, zeroes any partial bytes in destination memory, frees the destination buffer, calls `rudy_residency_abort_transfer`, and exits cleanly.

---

### 5.7 Fail-Closed Error Handling & Recovery

All runtime memory operations must fail closed:
1. **Short Disk Reads**: If the OS returns fewer bytes than `storage_span`, the transfer worker marks `RUDY_TRANSFER_ROLLED_BACK`. Partial buffers are zeroed and freed.
2. **Digest Mismatch**: If the destination SHA-256 does not match `content_sha256`, the block is rejected. The runtime never executes computation against unverified memory.
3. **Fallback Policy**:
   - If a layer prefetch fails due to transient memory pressure, the decoder can perform a synchronous retry after evicting non-essential cached layers.
   - If physical RAM allocation fails repeatedly, the runtime does not crash: it raises an explicit out-of-memory exception and terminates generation gracefully.

---

## 6. Implementation-Ready Task Breakdown for Phase R7

Phase R7 is organized into five prioritized, sequential sub-tasks. Implementation must commence only after Phase R4 and R5 code lands on `master`:

```text
+---------------------------------------------------------------------------------+
| Task R7.1: Native Tensor Handle & Residency Adapter                             |
|            - Define RudyNativeTensorHandle with generation and lease tokens     |
|            - Wire RudyNativeTensorRegistry into RudyResidencyManager            |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| Task R7.2: Decoder Layer Lifecycle Event Pipeline                               |
|            - Implement rudy_native_layer_enter / exit / lookahead hooks         |
|            - Connect decoder layer loop to sliding-window prefetcher            |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| Task R7.3: Lock Hierarchy Formalization & Thread-Safety Verification            |
|            - Enforce Level 1 -> Level 2 -> Level 3 -> Level 4 acquisition order |
|            - Validate with Helgrind / TSAN and concurrency stress tests         |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| Task R7.4: Chunked Copy, Cooperative Cancellation & Rollback Hardening          |
|            - Standardize 1 MiB chunk boundaries for all copy adapters           |
|            - Zero partial allocations on abort; enforce exact ledger balance    |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
| Task R7.5: Constrained-RAM Parity Certification & Empirical Telemetry Harness   |
|            - Execute BitNet 2B4T under 64 MiB / 128 MiB RAM budgets             |
|            - Verify 100% exact greedy token parity against unconstrained run    |
|            - Capture real RSS, pagefault, TTFT, and p50/p95 latency telemetry   |
+---------------------------------------------------------------------------------+
```

### Detailed Task Specifications

#### Task R7.1: Native Tensor Handle & Residency Adapter
- **File additions/edits**: `include/rudy/ai/native/tensor.h`, `src/ai/native/tensor.c`, `include/rudy/ai/native/residency_adapter.h`, `src/ai/native/residency_adapter.c`.
- **Requirements**:
  - Implement `rudy_native_tensor_handle_acquire` and `rudy_native_tensor_handle_release`.
  - Populate `RudyResidencyManager` directly from `RudyNativeTensorRegistry` entries at model load time.
  - Establish bidirectional mapping: `tensor_id <-> RudyNativeTensorDesc*`.

#### Task R7.2: Decoder Layer Lifecycle Event Pipeline
- **File additions/edits**: `include/rudy/ai/native/decoder.h`, `src/ai/native/decoder.c`.
- **Requirements**:
  - Insert lifecycle hooks into forward pass loop around each transformer block:
    ```c
    rudy_native_layer_enter(decoder_ctx, l);
    // Execute Attention + FFN kernels using leased tensor handles
    rudy_native_layer_prefetch_lookahead(decoder_ctx, l, lookahead_k);
    rudy_native_layer_exit(decoder_ctx, l);
    ```
  - Ensure unpinned layers outside the sliding window are evicted when RAM budget threshold is exceeded.

#### Task R7.3: Lock Hierarchy Formalization & Thread-Safety Verification
- **File additions/edits**: `src/ai/native/residency_adapter.c`, `tests/tiers/test_residency_concurrency.c`.
- **Requirements**:
  - Audit all mutex acquisition call sites to ensure strict descending order (Decoder -> Queue -> Residency -> Worker).
  - Add thread contention assertions verifying that locks are never held across blocking I/O calls.
  - Stress test with 16 concurrent worker threads simulating irregular generation pauses and cancellations.

#### Task R7.4: Chunked Copy, Cooperative Cancellation & Rollback Hardening
- **File additions/edits**: `src/ai/rudy_tensor_transfer.c`, `src/ai/rudy_tensor_file_adapter.c`, `src/ai/rudy_tensor_mmap_adapter.c`.
- **Requirements**:
  - Ensure all copy routines operate in $\le 1$ MiB chunks with mandatory cancellation checks before each chunk write.
  - Enforce zeroing and immediate freeing of partial destination buffers upon cancellation.
  - Verify that `allocated_ram_bytes` returns exactly to the pre-job level after cancellation or error rollback.

#### Task R7.5: Constrained-RAM Parity Certification & Empirical Telemetry Harness
- **File additions/edits**: `tests/test_suite_native_inference.c`, `tools/dev/rudy_native_memory_bench.c`.
- **Requirements**:
  - Implement automated test harness executing BitNet b1.58 2B4T under unconstrained RAM vs. 128 MiB vs. 64 MiB vs. 48 MiB budgets.
  - Compare generated greedy token sequences token-by-token. 100% equivalence required.
  - Capture and log real hardware telemetry via Windows CIM / K32 APIs.

---

## 7. Metrics, Certification Fixtures & Testing Methodology

### 7.1 Target Model Artifact

Certification testing will target the official, verified BitNet model:
- **File**: `models/ggml-model-i2_s.gguf`
- **Architecture**: `bitnet` (2B4T class, 30 layers, 332 tensors)
- **Embedding Dim**: 2560
- **Vocab Size**: 128,256
- **Storage Size on Disk**: ~1.15 GB (~1,234,000,000 bytes)
- **Average Layer Size**: ~38.2 MiB per transformer block

### 7.2 Benchmark Configuration Matrix

| Test Suite Fixture | Target RAM Budget | Lookahead $K$ | Working Set Capacity | Expected Behavior |
|---|---|---|---|---|
| **Fixture R7-A: Baseline** | 2048 MiB (Unconstrained) | Full model | All 30 layers fit in RAM | Zero evictions during decode loop; maximum throughput. |
| **Fixture R7-B: Multi-Layer** | 128 MiB (Constrained) | $K = 2$ | ~3 layers fit in RAM | Active sliding window; background prefetch streams 2 layers ahead. |
| **Fixture R7-C: Minimal** | 64 MiB (Constrained) | $K = 1$ | ~1.5 layers fit in RAM | Tight single-layer sliding window; immediate eviction of completed layers. |
| **Fixture R7-D: Boundary** | 48 MiB (Ultra-Constrained) | $K = 0$ | Single layer strictly cached | Pure demand-paged execution; zero lookahead prefetch. |

### 7.3 Mandatory Telemetry Metrics

For every test run, the harness must capture and record:

1. **Host Memory Telemetry**:
   - Peak Working Set (`WorkingSetSize` via `K32GetProcessMemoryInfo`).
   - Private Committed Memory (`PagefileUsage`).
   - Page Fault Delta (`PageFaultCount` hard vs. soft faults).
2. **I/O & Scheduling Performance**:
   - Total Storage Read Bytes.
   - Effective Storage Throughput (MiB/s).
   - Cache Hit Ratio ($\frac{\text{Cache Hits}}{\text{Total Tensor Accesses}} \times 100\%$).
   - Prefetch Hit Ratio ($\frac{\text{Prefetch Hits}}{\text{Prefetch Requests}} \times 100\%$).
3. **Inference Latency & Throughput**:
   - Time to First Token (TTFT, ms).
   - Autoregressive Generation Throughput (tokens/second).
   - Per-token latency percentiles (p50, p90, p95, p99 in milliseconds).
4. **Deterministic Correctness**:
   - 100% Exact Greedy Token Match ($T_0, T_1, \dots, T_N$) between Fixture R7-A and Fixtures R7-B, R7-C, R7-D across standard evaluation prompts.

### 7.4 Negative & Resilience Test Fixtures

1. **I/O Injection Failure**:
   - Inject simulated disk read failure or truncation at layer 15.
   - Invariant: Runtime must fail closed with clean error message; no segmentation faults, memory corruption, or dangling pointer dereferences.
2. **Mid-Stream Cancellation Latency**:
   - Trigger generation cancellation mid-decode while 4 workers are actively copying weights.
   - Invariant: Cancellation latency $\le 5$ ms; all workers exit; allocated memory returns to pre-job state.
3. **Stale Generation Race Stress Test**:
   - Rapidly advance layers while worker threads simulate artificial transfer delays.
   - Invariant: Zero use-after-free; generational check rejects invalid handles.
4. **Digest Corruption Injection**:
   - Invert a single bit in destination buffer prior to `rudy_transfer_verify_memory_sha256`.
   - Invariant: Verification fails; transfer is aborted; corrupt buffer is discarded.

---

## 8. Certification Readiness & Gate Conditions

Phase R7 cannot be certified in isolation. The dependency chain across the native runtime phases is strictly linear:

```text
Phase R0: Immutable Baseline & Freeze          [COMPLETE]
   |
Phase R1: Real Tensor Binding                  [COMPLETE]
   |
Phase R2: Native BitNet Tokenizer              [COMPLETE]
   |
Phase R3: Scalar Reference Math                [PENDING]
   |
Phase R4: BitNet Real Forward Pass             [PENDING]
   |
Phase R5: KV Cache + Decode Loop               [PENDING]
   |
Phase R6: AVX2 Kernels                         [PENDING]
   |
Phase R7: Native Memory Scheduler Integration  [AUDITED - AWAITING R4/R5]
   |
BitNet Native Full Parity Certification        [GATE]
```

### Official Gate Criteria for Phase R7 Sign-Off
1. The native forward pass (R4) and generation loop (R5) are fully operational and producing verified tokens.
2. The layer lifecycle hooks are integrated directly into the decoder graph without llama.cpp dependencies.
3. Fixture R7-C (64 MiB RAM budget on BitNet b1.58 2B4T) executes to completion.
4. Peak host working set memory remains strictly constrained under the configured threshold.
5. All greedy output tokens match unconstrained baseline execution with 100% exact parity.

Until the above conditions are empirically measured on host hardware and verified via automated test suites, **Phase R7 remains strictly planned and audited, with no false claims of runtime certification**.
