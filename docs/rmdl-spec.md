# RMDL Format Specification — v1

**Status:** Frozen specification for Rudy Model format **v1** (`RMDL_VERSION = 1`).
**Rule:** This document is authoritative (`docs/opcodes.md` rule: *doc wins*). If code and
this spec disagree, the code is fixed. The spec is discovered from the shipped readers and
writers (`src/ai/ai_model_format.c`, `include/rudy/ai/ai_model_format.h`,
`include/rudy/ai/ai_quant_pack.h`, `src/ai/ai_gguf_converter.c`, `src/ai/ai_mlx_converter.c`,
`src/ai/ai_rmdl_to_gguf.c`, `src/ai/ai_rmdl_to_mlx.c`, `src/ai/ai_rmdl_to_safetensors.c`) —
nothing here is aspirational.

---

## 1. Overview

An `.rmdl` file is a little-endian, fully packed binary container for a neural module:
its layer graph, parameter tensors (optionally quantized), scalar configuration, and an
optional embedded tokenizer. All multi-byte integers are **little-endian**. All structs are
declared under `#pragma pack(push, 1)` — there is **no padding anywhere** in the on-disk
layout, which is why mmap readers must dereference through `memcpy` helpers
(`rmdlReadU32/U64/F32`), never through cast pointers.

```
┌──────────────────────────────┐  offset 0
│ RmdlHeader (64 bytes)        │
├──────────────────────────────┤
│ Metadata (metadataLen bytes) │  semicolon key=value payload
├──────────────────────────────┤
│ Layer table (layerCount ×    │
│   113-byte packed entries)   │
├──────────────────────────────┤
│ Tensor descriptor table      │  (nameLen+name+ndim+shape[8]+
│                              │    totalElements+offset) per tensor
├──────────────────────────────┤
│ Weights stream (weightsLen   │  per-tensor encoding chosen by flags
│   bytes across all tensors)  │
├──────────────────────────────┤
│ Vocabulary (optional,        │  present iff vocabCount > 0
│   vocabLen bytes)            │
├──────────────────────────────┤
│ "ENDR" trailer (4 bytes)     │
└──────────────────────────────┘
```

## 2. Header (64 bytes)

| Off | Size | Field | Meaning |
|----:|-----:|-------|---------|
| 0 | 4 | `magic[4]` | ASCII `"RMDL"` |
| 4 | 4 | `version` | u32. `1` for this spec. See §10 |
| 8 | 4 | `flags` | u32 bit-flags: precision + optimizer (§4) |
| 12 | 8 | `timestamp` | u64 unix creation time (`time(NULL)`); **not** deterministic |
| 20 | 4 | `layerCount` | u32 entries in the layer table |
| 24 | 4 | `tensorCount` | u32 entries in the tensor descriptor table |
| 28 | 8 | `totalElements` | u64 cumulative scalar elements across all tensors |
| 36 | 4 | `metadataLen` | u32 byte length of the metadata section (§7) |
| 40 | 4 | `graphLen` | u32 = `layerCount × sizeof(SerializedLayer)` (= 113 × layerCount) |
| 44 | 8 | `weightsLen` | u64 total byte length of the weights stream (§6) |
| 52 | 4 | `checksum` | u32 Adler-32 of the **metadata section only** (§9) |
| 56 | 4 | `vocabCount` | u32 token count of the embedded vocabulary (0 = absent) |
| 60 | 4 | `vocabLen` | u32 byte length of the embedded vocabulary payload |

Writers must `memset` the header to zero first, so the vocab fields are `0/0` unless an
embedded tokenizer is actually attached (the GGUF converter path attaches it).

## 3. Layer table — `SerializedLayer` (113 bytes each, packed)

| Off | Size | Field | Meaning |
|----:|-----:|-------|---------|
| 0 | 64 | `typeName[64]` | NUL-terminated module type (`"Linear"`, `"BatchNorm1d"`, …) |
| 64 | 4 | `inFeatures` | i32 |
| 68 | 4 | `outFeatures` | i32 |
| 72 | 1 | `hasBias` | u8 0/1 |
| 73 | 8 | `eps` | f64 (norm layers) |
| 81 | 8 | `momentum` | f64 |
| 89 | 8 | `dropoutP` | f64 |
| 97 | 4 | `weightTensorIdx` | i32 index into the tensor table (-1 = none) |
| 101 | 4 | `biasTensorIdx` | i32 |
| 105 | 4 | `meanTensorIdx` | i32 |
| 109 | 4 | `varTensorIdx` | i32 |

`graphLen` is redundant with `layerCount × 113`; readers trust bounds checks over both.

## 4. Flag registry (`header.flags`, u32)

### 4.1 Precision flags (lower 16 bits) — one may be set

| Flag | Value | Encoding (per tensor §6) |
|------|------:|--------------------------|
| `RMDL_FLAG_FP64` | `0x0001` | raw IEEE-754 double LE |
| `RMDL_FLAG_FP32` | `0x0002` | IEEE-754 float LE |
| `RMDL_FLAG_INT8` | `0x0004` | N-bit packed, n=8 |
| `RMDL_FLAG_INT4` | `0x0008` | N-bit packed, n=4 |
| `RMDL_FLAG_BIT1` | `0x0010` | binary sign bitmap |
| `RMDL_FLAG_TERNARY` | `0x0020` | BitNet b1.58, 2-bit codes |
| `RMDL_FLAG_INT2` | `0x0040` | N-bit packed, n=2 |
| `RMDL_FLAG_INT3` | `0x0080` | N-bit packed, n=3 |
| `RMDL_FLAG_INT5` | `0x0100` | N-bit packed, n=5 |
| `RMDL_FLAG_INT6` | `0x0200` | N-bit packed, n=6 |
| `RMDL_FLAG_INT7` | `0x0400` | N-bit packed, n=7 |
| `RMDL_FLAG_FP16` | `0x0800` | IEEE-754 half, u16 LE |
| `RMDL_FLAG_BF16` | `0x1000` | bfloat16, u16 LE |
| `RMDL_FLAG_BIT05` | `0x2000` | VQ group-sign, 16 weights/bit |
| `RMDL_FLAG_BIT025` | `0x4000` | VQ group-sign, 32 weights/bit |
| `RMDL_FLAG_BIT0125` | `0x8000` | VQ group-sign, 64 weights/bit |

### 4.2 Optimization flags (upper 16 bits) — modifiers

| Flag | Value | Meaning |
|------|------:|---------|
| `RMDL_FLAG_MIXED_PRECISION` | `0x00010000` | per-tensor precision routing active (sensitive layers such as embedding/lm_head/norms stay INT8/FP16) |
| `RMDL_FLAG_BLOCK_SCALED` | `0x00020000` | fine-grained block/group scaling |
| `RMDL_FLAG_OUTLIER_FILTER` | `0x00040000` | outlier deadzone & clipping applied |
| `RMDL_FLAG_NOISE_OPTIMIZED` | `0x00080000` | full noise-reduction pipeline |
| `RMDL_FLAG_PRUNED` | `0x00100000` | magnitude/structured pruning applied |
| `RMDL_FLAG_Q8_0` | `0x00200000` | block 32-elem INT8 + FP16 scale (GGML Q8_0 parity) |
| `RMDL_FLAG_Q4_0` | `0x00400000` | block 32-elem 4-bit + FP16 scale (GGML Q4_0 parity) |
| `RMDL_FLAG_Q3_0` | `0x00800000` | block 32-elem 3-bit + FP16 scale (14 B/block) |
| `RMDL_FLAG_Q2_0` | `0x01000000` | block 32-elem 2-bit + FP16 scale (10 B/block) |
| `RMDL_FLAG_Q1_0` | `0x02000000` | block 32-elem 1-bit + FP16 scale (6 B/block) |
| `RMDL_FLAG_Q05_0` | `0x04000000` | block 64-elem 0.5-bit + FP16 scale (6 B/block) |
| `RMDL_FLAG_Q025_0` | `0x08000000` | block 128-elem 0.25-bit + FP16 scale (6 B/block) |
| `RMDL_FLAG_Q1_58_0` | `0x10000000` | block 32-elem ternary + FP16 scale (10 B/block) |
| `RMDL_FLAG_TOPIC_INDEXED` | `0x20000000` | semantic topic-indexed sparse FFN |
| `RMDL_FLAG_CEREBELLUM` | `0x40000000` | cerebellar micro-router (sparse FFN) |
| `RMDL_FLAG_MMAP` | `0x80000000` | zero-copy mmap streaming intended |
| `RMDL_FLAG_OPTIMIZED_MASK` | `0x000F0000` | mask of the four optimization modifiers |

Effective per-tensor precision (`tFlags`): if `MIXED_PRECISION` is set, `tFlags` comes from
`rmdlGetTensorPrecision(name, flags, ndim, totalElements)` (layer-aware routing); otherwise
`tFlags = flags & ~RMDL_FLAG_OPTIMIZED_MASK`. Readers apply the identical rule, so writer
and reader agree without any extra metadata.

## 5. Tensor descriptor table (per tensor, variable length)

```
u32  nameLen          (excludes NUL; writers reject nameLen >= 128)
u8   name[nameLen]    ASCII tensor key (no NUL stored in-file)
u32  ndim             (1..8)
u64  shape[8]         ndim used, rest 0
u64  totalElements
u64  offset           element index of this tensor's first scalar (cumulative)
```

Tensor names of converted LLMs follow the GGUF convention (`blk.<n>.attn_q`, …); the
mixed-precision router keys on the `blk.` prefix.

## 6. Weights stream encodings

For each tensor in table order, the stream holds exactly
`rmdlCalculateTensorWeightBytes(totalElements, tFlags)` bytes:

| tFlags | Layout | Determinism |
|--------|--------|-------------|
| FP64 | `f64` × n, LE | bit-exact |
| FP32 | `f32` × n, LE | bit-exact |
| FP16 / BF16 | `u16` × n, LE | lossy (half precision) |
| Q8_0 | blocks of 32: `u16` FP16 scale `d` + 32 × `i8` `qs` (34 B) | lossy |
| Q4_0 | blocks of 32: `u16 d` + 16 B nibbles (18 B) | lossy |
| Q3_0 | blocks of 32: `u16 d` + 12 B (14 B) | lossy |
| Q2_0 | blocks of 32: `u16 d` + 8 B (10 B) | lossy |
| Q1_0 | blocks of 32: `u16 d` + 4 B (6 B) | lossy |
| Q1_58_0 | blocks of 32: `u16 d` + 8 B, 2-bit codes `0=0,1=+1,2=-1` (10 B) | lossy |
| Q05_0 | blocks of 64: `u16 d` + 4 B (6 B) | lossy |
| Q025_0 | blocks of 128: `u16 d` + 4 B (6 B) | lossy |
| BIT1 | `f32 scale` (mean \|x\|) + ⌈n/8⌉ bytes; bit=1 ⟺ x ≥ 0; LSB-first | lossy |
| TERNARY | `f32 scale` (mean \|x\| + 1e-7) + ⌈n/4⌉ bytes; 2-bit codes LSB-first | lossy |
| BIT05/025/0125 | `f32 scale` (mean \|x\|) + sign bits, one bit per group of 16/32/64 weights; bit=1 ⟺ group sum ≥ 0; 8 group-bits/byte, LSB-first | lossy |
| INT2–INT8 | `f32 scale` (MSE-optimal search) + bit-packed values, `nBits` per element, LSB-first, 8192-element batches | lossy |

Packing conventions shared by the sub-byte encodings: elements are consumed in order,
packed **least-significant-bit first** into bytes, and the final partial block is
zero-padded. Block-quantized tensors with a non-multiple-of-QK tail zero-pad the
missing elements before quantization (`totalElements` remains authoritative).

`weightsLen` is the sum over tensors of the table above. `header.totalElements` is the
sum of tensor element counts (the cumulative `offset` value), independent of encoding.

## 7. Metadata section

A single UTF-8 string of `;`-separated `key=value` pairs, no spaces, values may contain
any bytes except `;`. The writer always emits first:

```
framework=RudyLang;version=<RUDY_VERSION>;architecture=<Sequential|Module>;format=RMDL_V1
```

then appends, in order:

1. user `extraMeta` dict entries (string values only, `;k=v`);
2. auto-persisted top-level scalar config from the model dict (`dim`, `heads`,
   `intermediate_dim`, `num_topics`, …). Structural/derived keys are skipped
   (`type`, `layers`, `state_dict`, `tensors`, `parameters`, `device`, `training`,
   `filepath`, `__filepath__`, `__rmdl_mmap__`, `mmap`, `metadata`, `metadata_raw`,
   `precision`, `flags`); `extraMeta` wins on conflicts. Numbers serialize with `%.17g`,
   bools as `true`/`false`.

Reader semantics: pairs are parsed back into the returned model dict; `layers=<n>` is a
reserved key read by the loader to size the layer graph; known extensions append plain
pairs (e.g. the dendritic injector appends
`;dendritic=true;num_dendrites=<n>;dendritic_act=silu;dendritic_alpha=<x>`). The metadata
buffer is 4096 bytes; writers stop appending before overflow. Keys are case-sensitive.

## 8. Vocabulary section

Present iff `vocabCount > 0`. `vocabLen` bytes follow the weights stream, before the
trailer. The GGUF→RMDL converter attaches the source tokenizer here. Native engine
exports leave the section absent.

## 9. Integrity

* `checksum` = **Adler-32** over the metadata section only
  (`a = 1`, `b = 0`; per byte: `a = (a + byte) % 65521`, `b = (b + a) % 65521`;
  result `(b << 16) | a`). It is a config-integrity check, **not** a weights digest.
* Structural corruption is caught at load time by: magic check, `ENDR` trailer check,
  per-field bounds checks (`nameLen < 128`, section lengths vs file size), and
  truncation handling (a truncated weights stream zero-fills the remaining tensors
  instead of failing the whole load).
* The weights stream has **no** checksum in v1. Tools wanting stronger guarantees
  should checksum the whole file externally.

## 10. Versioning policy (enforced)

* `RMDL_VERSION` is the current format version (= 1). Writers always emit it.
* **Refuse-future:** every loading/convert path MUST reject `version > RMDL_VERSION`
  with an error naming both versions (implemented in `rmdlLoadModel` stdio + mmap,
  `rudy model` CLI, and the RMDL→GGUF / RMDL→MLX / RMDL→safetensors / dendritic-inject
  tools). Reading a future format silently would corrupt semantics.
* **Accept-past:** `version ≤ RMDL_VERSION` is accepted. There is no v0; v1 is the
  first version, so today this simply means "version 1 loads".

## 11. Round-trip guarantees

| Path | Guarantee |
|------|-----------|
| Export → export of the same in-memory model (FP64/FP32) | **Byte-identical file** except `header.timestamp` (creation time) — serialization is deterministic. Loaded FP64/FP32 values are bit-exact to what was written (raw `f64`/`f32` copy). |
| RMDL FP64/FP32 export → load → inference | Loaded module produces valid output; the FP64/FP32 weight values the loader reads are bit-exact to the file payload. |
| RMDL FP64/FP32 export → load → re-export | Magic/version/flags/precision/layer structure and config metadata are preserved, but the loader **rebuilds the module dict** (it materializes norm-stat slots and re-collects tensors), so the re-exported tensor table may differ from the original file's (e.g. a loaded `Sequential` may carry additional entries). This is loader semantics, not a format violation: the re-exported file is a structurally valid v1 container. |
| RMDL lossy precision (FP16/BF16/INT*/BIT*/TERNARY/Q*) export → load → re-export | Re-export is deterministic for the same in-memory values (scale search is deterministic), but loaded values differ from the pre-export originals within the precision's tolerance. |
| GGUF → RMDL → GGUF | **Not bit-stable in general.** GGUF K-quants (Q4_K_M, …) have no RMDL registry entry, so tensors are dequantized and requantized (default alias `q4_k_m` → `Q4_0 + MIXED_PRECISION + NOISE_OPTIMIZED`). Structural parity is guaranteed instead: tensor names/shapes/counts, architecture, and config metadata survive the round trip, and numerics agree within the target precision's tolerance. |
| Any RMDL → MLX / safetensors | Tensor names/shapes preserved; dtype mapping documented at each converter; values within the target dtype's tolerance. |

## 12. Precision-string aliases (converters & export API)

`rmdlStringToFlag` accepts (case-insensitive substrings): `fp64`/`64bit`/`double`,
`fp32`/`float`, `fp16`/`half`, `bf16`, `int2`…`int8` (aliases `bit2`…`bit8`),
`bit1`/`binary`, `ternary`/`bit1.58`, `bit0.5`/`vq16`, `bit0.25`/`vq32`,
`bit0.125`/`vq64`, `q8_0`/`block_q8`, `q4_0`/`block_q4`, `q3`/`q3_k`, `q2`, `q1`,
`q1_58`/`b1.58`, `q05`/`block_0.5`, `q025`/`block_0.25`.
Special: `q4_k_m`/`q4_k`/`k_m`/`k-m` and `default`/`def` map to
`Q4_0 + MIXED_PRECISION + NOISE_OPTIMIZED` (GGUF K-quant input requant target), and the
empty string selects the same default. Comma/semicolon/plus/space-separated suffixes are
truncated — pass one alias per call.

## 13. Reference constants

Block sizes (bytes, packed): Q8_0 34, Q4_0 18, Q3_0 14, Q2_0 10, Q1_0 6, Q1_58_0 10,
Q05_0 6 (64 elem), Q025_0 6 (128 elem). Block element counts (`RMDL_QK*`): 32 for
Q8_0/Q4_0/Q3_0/Q2_0/Q1_0/Q1_58_0, 64 for Q05_0, 128 for Q025_0.
Layer entry: 113 bytes. Header: 64 bytes. Trailer: 4 bytes (`"ENDR"`).
