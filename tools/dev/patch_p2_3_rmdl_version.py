#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2-3: strict RMDL version enforcement (refuse-future) at every load/convert path.

Idempotent, CRLF/LF tolerant, atomic writes. Adds `version > RMDL_VERSION` refusals to:
  1. rmdlLoadModel stdio reader      (src/ai/ai_model_format.c)
  2. rmdlLoadModelMmap reader        (src/ai/ai_model_format.c)
  3. `rudy model` CLI inspector      (src/ai/ai_model_cli.c)
  4. RMDL->GGUF converter            (src/ai/ai_rmdl_to_gguf.c)
  5. RMDL->MLX converter             (src/ai/ai_rmdl_to_mlx.c)
  6. RMDL->SafeTensors converter     (src/ai/ai_rmdl_to_safetensors.c)
  7. dendritic bridge injector       (src/ai/ai_dendritic_transformer.c)

rmdlGetModelInfo deliberately stays version-agnostic (diagnostics may inspect
future files); the LoRA path is protected transitively via rmdlLoadModel.
Acceptance: refuse-future, accept-past (docs/rmdl-spec.md section 10)."""
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tools/dev -> repo root
report = []


def eol_of(text):
    return "\r\n" if "\r\n" in text[:4000] else "\n"


def load(path):
    with io.open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def save(path, text):
    tmp = path + ".p23tmp"
    with io.open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def insert_after(text, anchor_lines, block_lines, tag, marker):
    eol = eol_of(text)
    anchor = eol.join(anchor_lines)
    block = eol.join(block_lines)
    if marker in text:
        report.append("skip:" + tag)
        return text
    i = text.find(anchor)
    if i < 0:
        report.append("ANCHOR-MISS:" + tag)
        return None
    j = i + len(anchor)
    report.append("ok:" + tag)
    return text[:j] + block + text[j:]


def replace_block(text, old_lines, new_lines, tag):
    """Upgrade a previously-installed block (idempotent via new-content check)."""
    eol = eol_of(text)
    old = eol.join(old_lines)
    new = eol.join(new_lines)
    if new in text:
        report.append("skip:" + tag)
        return text
    if old not in text:
        report.append("OLD-MISS:" + tag)
        return None
    report.append("upgrade:" + tag)
    return text.replace(old, new)


# ---------- src/ai/ai_model_format.c (two readers) ----------
p = os.path.join(ROOT, "src", "ai", "ai_model_format.c")
t = load(p)
# upgrade: previously-installed mmap block dereferenced pHeader AFTER
# rmdlMmapClose() (use-after-unmap -> SIGSEGV on the error path).
t = replace_block(
    t,
    ['    if (pHeader->version > RMDL_VERSION) {',
     '        rmdlMmapClose(mf);',
     '        runtimeError("Unsupported future RMDL version %u in \'%s\' (this build supports v%d); refusing to load",',
     '                     pHeader->version, filepath, RMDL_VERSION);',
     '        return NONE_VAL;',
     '    }'],
    ['    if (pHeader->version > RMDL_VERSION) {',
     '        uint32_t badVer = pHeader->version; /* copy BEFORE unmapping */',
     '        rmdlMmapClose(mf);',
     '        runtimeError("Unsupported future RMDL version %u in \'%s\' (this build supports v%d); refusing to load",',
     '                     badVer, filepath, RMDL_VERSION);',
     '        return NONE_VAL;',
     '    }'],
    "mmap-copy-before-unmap")
if t is None:
    sys.exit(1)
save(p, t)
t = load(p)
t = insert_after(
    t,
    ['    if (memcmp(header.magic, RMDL_MAGIC, 4) != 0) {',
     '        if (streamBuf) free(streamBuf);',
     '        fclose(f);',
     "        runtimeError(\"Invalid model format in '%s': expected magic 'RMDL'\", filepath);",
     '        return NONE_VAL;',
     '    }'],
    ['', '    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */',
     '    if (header.version > RMDL_VERSION) {',
     '        if (streamBuf) free(streamBuf);',
     '        fclose(f);',
     '        runtimeError("Unsupported future RMDL version %u in \'%s\' (this build supports v%d); refusing to load",',
     '                     header.version, filepath, RMDL_VERSION);',
     '        return NONE_VAL;',
     '    }'],
    "stdio-reader", "header.version > RMDL_VERSION")
if t is None:
    sys.exit(1)
t = insert_after(
    t,
    ['    if (memcmp(pHeader->magic, RMDL_MAGIC, 4) != 0) {',
     '        rmdlMmapClose(mf);',
     "        runtimeError(\"Invalid model format in '%s': expected magic 'RMDL'\", filepath);",
     '        return NONE_VAL;',
     '    }'],
    ['', '    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */',
     '    if (pHeader->version > RMDL_VERSION) {',
     '        uint32_t badVer = pHeader->version; /* copy BEFORE unmapping */',
     '        rmdlMmapClose(mf);',
     '        runtimeError("Unsupported future RMDL version %u in \'%s\' (this build supports v%d); refusing to load",',
     '                     badVer, filepath, RMDL_VERSION);',
     '        return NONE_VAL;',
     '    }'],
    "mmap-reader", "pHeader->version > RMDL_VERSION")
if t is None:
    sys.exit(1)
save(p, t)

# ---------- src/ai/ai_model_cli.c ----------
p = os.path.join(ROOT, "src", "ai", "ai_model_cli.c")
t = load(p)
t = insert_after(
    t,
    ['    if (fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, RMDL_MAGIC, 4) != 0) {',
     "        fprintf(stderr, \"Error: '%s' is not a valid Rudy Binary Model (.rmdl)\\n\", modelPath);",
     '        fclose(f);',
     '        return 1;',
     '    }'],
    ['', '    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */',
     '    if (h.version > RMDL_VERSION) {',
     '        fprintf(stderr, "Error: \'%s\' is RMDL version %u; this build supports v%d (refusing future version)\\n",',
     '                modelPath, h.version, RMDL_VERSION);',
     '        fclose(f);',
     '        return 1;',
     '    }'],
    "cli-inspector", "refusing future version")
if t is None:
    sys.exit(1)
save(p, t)

# ---------- src/ai/ai_rmdl_to_gguf.c ----------
p = os.path.join(ROOT, "src", "ai", "ai_rmdl_to_gguf.c")
t = load(p)
t = insert_after(
    t,
    ['    if (fread(&header, sizeof(RmdlHeader), 1, fIn) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {',
     "        fprintf(stderr, \"[RMDL->GGUF] Error: '%s' is not a valid RMDL container\\n\", rmdlPath);",
     '        if (inBuf) free(inBuf);',
     '        fclose(fIn);',
     '        return false;',
     '    }'],
    ['', '    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */',
     '    if (header.version > RMDL_VERSION) {',
     '        fprintf(stderr, "[RMDL->GGUF] Error: \'%s\' is RMDL v%u; this build supports v%d (refusing future version)\\n",',
     '                rmdlPath, header.version, RMDL_VERSION);',
     '        if (inBuf) free(inBuf);',
     '        fclose(fIn);',
     '        return false;',
     '    }'],
    "rmdl-to-gguf", "refusing future version")
if t is None:
    sys.exit(1)
save(p, t)

# ---------- src/ai/ai_rmdl_to_mlx.c ----------
p = os.path.join(ROOT, "src", "ai", "ai_rmdl_to_mlx.c")
t = load(p)
t = insert_after(
    t,
    ['    if (fread(&header, sizeof(RmdlHeader), 1, fIn) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {',
     "        fprintf(stderr, \"[RMDL->MLX] Error: '%s' is not a valid RMDL container\\n\", rmdlPath);",
     '        fclose(fIn);',
     '        return false;',
     '    }'],
    ['', '    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */',
     '    if (header.version > RMDL_VERSION) {',
     '        fprintf(stderr, "[RMDL->MLX] Error: \'%s\' is RMDL v%u; this build supports v%d (refusing future version)\\n",',
     '                rmdlPath, header.version, RMDL_VERSION);',
     '        fclose(fIn);',
     '        return false;',
     '    }'],
    "rmdl-to-mlx", "refusing future version")
if t is None:
    sys.exit(1)
save(p, t)

# ---------- src/ai/ai_rmdl_to_safetensors.c ----------
p = os.path.join(ROOT, "src", "ai", "ai_rmdl_to_safetensors.c")
t = load(p)
t = insert_after(
    t,
    ['    if (fread(&header, sizeof(RmdlHeader), 1, fIn) != 1 || memcmp(header.magic, RMDL_MAGIC, 4) != 0) {',
     "        fprintf(stderr, \"[RMDL->SafeTensors] Error: '%s' is not a valid RMDL container\\n\", rmdlPath);",
     '        fclose(fIn);',
     '        return false;',
     '    }'],
    ['', '    /* P2-3 spec enforcement: refuse-future (docs/rmdl-spec.md section 10) */',
     '    if (header.version > RMDL_VERSION) {',
     '        fprintf(stderr, "[RMDL->SafeTensors] Error: \'%s\' is RMDL v%u; this build supports v%d (refusing future version)\\n",',
     '                rmdlPath, header.version, RMDL_VERSION);',
     '        fclose(fIn);',
     '        return false;',
     '    }'],
    "rmdl-to-safetensors", "refusing future version")
if t is None:
    sys.exit(1)
save(p, t)

# ---------- src/ai/ai_dendritic_transformer.c ----------
p = os.path.join(ROOT, "src", "ai", "ai_dendritic_transformer.c")
t = load(p)
t = insert_after(
    t,
    ['    if (memcmp(header.magic, "RMDL", 4) != 0) { fclose(src); return false; }'],
    ['    if (header.version > RMDL_VERSION) { fprintf(stderr, "[Dendritic] Error: \'%s\' is RMDL v%u; this build supports v%d (refusing future version)\\n", inPath, header.version, RMDL_VERSION); fclose(src); return false; }'],
    "dendritic-inject", "refusing future version")
if t is None:
    sys.exit(1)
save(p, t)

print("[" + "; ".join(report) + "]")
