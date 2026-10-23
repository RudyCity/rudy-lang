#ifndef _WIN32
#include <strings.h>
#define _stricmp(a, b) strcasecmp((a), (b))
#endif
#include "rudy/tooling/skills_cli.h"
#include "rudy/core/diagnostic.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <stdarg.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#define MKDIR(path) _mkdir(path)
#else
#include <unistd.h>
#include <dirent.h>
#define MKDIR(path) mkdir(path, 0755)
#endif

static const RudySkillInfo SKILLS[] = {
    { "rudy-syntax-fundamentals", "syntax", "Rudy Syntax Fundamentals",
      "Core syntax, types (int, float, str, bool, list, dict, set, tuple), control flow, OOP classes, exceptions, PEP 678, @property, comprehensions, match/case, unpacking.",
      "When writing, reviewing, or refactoring Rudy (.rdy) source code, or understanding language syntax, semantics, and idioms." },
    { "rudy-concurrency", "concurrency", "Concurrency, AsyncIO & Actor Model",
      "asyncio coroutines, event loop, async with/for, lock-free actor model (spawn, send, recv), OS-level threading, Mutex/Semaphore locks, socket networking, HTTP client/server.",
      "When building async I/O services, multi-threaded pipelines, message-passing actor systems, or high-concurrency network servers." },
    { "rudy-perf-engineering", "perf", "Performance Engineering & Hardware Acceleration",
      "Tier-2 optimizing JIT, CUDA GPU compute, SIMD 256-bit vectorization, multi-byte super-instructions, generational GC (Gen 0/1), write barriers, and --profile opcode analysis.",
      "When optimizing numerical algorithms, matrix multiplication, GC latency, or low-level runtime speed." },
    { "rudy-stdlib", "stdlib", "Standard Library Reference",
      "Complete module APIs for math, json, os, sys, time, random, hashlib, sqlite3, traceback, unittest, url, glob, re, argparse, base64, csv, socket, http, copy, io, requests, contextlib, pathlib, subprocess, tempfile, functools, collections, statistics, and logging.",
      "When looking up standard library APIs, file I/O operations, cryptographic functions, database persistence, command-line arguments, or regular expressions." },
    { "rudy-tooling", "tooling", "Rudy CLI Tooling & Workflows",
      "Unified CLI commands: run, run-model (direct in-place RMDL & GGUF), build (.exe), transpile (C11/WASM), format, test (unittest runner), serve (OpenAI API server), doctor, skills (AI agent skills), pkg, dev, rdb debugger, and REPL.",
      "When managing Rudy projects, packaging binaries, formatting code, managing dependencies, or setting up build automation." },
    { "rudy-internals", "internals", "Compiler & Virtual Machine Internals",
      "Pratt expression parser, AST statement parsing, bytecode emission, call frame stack, dispatch loop, mark-and-sweep GC with write barriers, object tagged union, and C extension embedding.",
      "When contributing to Rudy source code, adding new opcodes, extending the C runtime engine, or debugging VM internals." },
    { "rudy-enterprise", "enterprise", "Enterprise Distributed Systems",
      "OpenTelemetry distributed tracing, Prometheus metrics, RFC 7519 HMAC-SHA256 JWT, RBAC permissions, hash-chained audit logging, FIFO ring-buffer queues with DLQ, and Redlock mutex.",
      "When implementing production-grade observability, microservice resilience, rate limiting, distributed caching, or enterprise security." },
    { "rudy-edge", "edge", "Serverless Edge & Cloudflare Workers",
      "Cloudflare Workers runtime, Edge KV, D1 SQL database, R2 object storage, Vectorize vector DB, Workers AI inference, Queues, Cron triggers, SSE streaming, Durable Objects, and Hyperdrive.",
      "When building edge functions, serverless microservices, CDN edge caching, or Cloudflare Workers." },
    { "rudy-ai-and-deep-learning", "ai", "AI, Deep Learning & Neural Assembly",
      "PyTorch native parity (torch & torch.linalg), SIMD AVX2 elementary math & comparisons, advanced tensor indexing & manipulation, modern activations (Mish/Softplus/ELU/SELU/Hardswish) & HuberLoss, native CUDA GPU autograd DAG & SDPA, direct in-place GGUF LLM inference (zero-convert, zero temp files, auto GPU offload), native OpenAI server (rudy serve & openai.serve), FlashAttention-2, multimodal CLIP/Whisper, SSM/Mamba, 1-bit BitNet ternary quantization, and Neural Assembly (.rasm) AOT compilation & training.",
      "When designing or training neural models, running local LLMs, serving OpenAI-compatible APIs, compiling models to assembly, or building autonomous AI testing pipelines." },
    { "rudy-c-extension-embedding", "c-ext", "Native C Extensions & Host Embedding",
      "Native C API SDK (include/rudy/), NativeFn signature, registerBuiltin() module registration, C data type conversions, GC safety discipline (push(OBJ_VAL(x))), and embedding Rudy into host C/C++ applications.",
      "When writing native C extension modules, interfacing with C libraries, or embedding Rudy into existing C/C++ games or desktop engines." },
    { "rudy-mobile-and-crossplatform", "mobile", "Mobile (Android/iOS) & Flutter Integration",
      "Flutter Engine embedder & 2-way platform channels (import flutter), embedding Rudy runtime in Android via NDK/JNI, embedding in iOS via Swift/Objective-C frameworks, mobile lifecycle management, and thread safety.",
      "When building or deploying mobile applications on Android or iOS, or integrating Rudy logic with Flutter / Dart user interfaces." },
    { "rudy-polyglot-and-web", "polyglot", "Polyglot Web, JS/TS, React SSR & WebSocket",
      "Polyglot JavaScript/TypeScript engine (import js, QuickJS-NG/V8), React JSX VDOM parsing, SSR (render_to_string), Node.js module shims (fs, path, events), RFC 6455 WebSocket Server, WebGPU compute backend, and WebAssembly engine.",
      "When executing JS/TS within Rudy, rendering React SSR on the server, building real-time WebSocket applications, or creating canvas GUI desktop windows." },
    { "rudy-testing-and-benchmarking", "testing", "Testing, Benchmarking & QA Engineering",
      "Native unittest module (TestCase & runner), 200 C unit test suites (tests/test_runner.c), micro-benchmark suites (benchmarks/*.rdy), ASan/Valgrind memory leak verification, and automated CI test pipelines.",
      "When writing unit tests in Rudy (.rdy), executing core regression test suites, running performance micro-benchmarks, or validating memory safety." },
    { "rudy-lang", "hub", "RudyLang Master Guide & Orchestrator",
      "Master overview and orchestrator for the entire Rudy ecosystem, 14 specialized skills map, architecture standards, mandatory 6-step AGENTS.md workflow, standard library cheatsheet, and cross-domain navigation.",
      "When needing a high-level architectural overview of RudyLang, navigating the skill ecosystem, or orchestrating multi-domain development tasks." }
};

static const int SKILL_COUNT = (int)(sizeof(SKILLS) / sizeof(SKILLS[0]));

int getRudySkillCount(void) {
    return SKILL_COUNT;
}

const RudySkillInfo* getRudySkill(int index) {
    if (index < 0 || index >= SKILL_COUNT) return NULL;
    return &SKILLS[index];
}

static bool strEqualsIgnoreCase(const char* a, const char* b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

static bool strContainsIgnoreCase(const char* haystack, const char* needle) {
    if (!haystack || !needle) return false;
    size_t nlen = strlen(needle);
    if (nlen == 0) return true;
    size_t hlen = strlen(haystack);
    if (hlen < nlen) return false;
    for (size_t i = 0; i <= hlen - nlen; i++) {
        bool match = true;
        for (size_t j = 0; j < nlen; j++) {
            if (tolower((unsigned char)haystack[i + j]) != tolower((unsigned char)needle[j])) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

const RudySkillInfo* findRudySkill(const char* query) {
    if (query == NULL || strlen(query) == 0) return NULL;

    /* 1. Exact name match (e.g. 'rudy-syntax-fundamentals') */
    for (int i = 0; i < SKILL_COUNT; i++) {
        if (strEqualsIgnoreCase(SKILLS[i].name, query)) return &SKILLS[i];
    }

    /* 2. Short name match (e.g. 'syntax', 'stdlib', 'edge', 'ai', 'hub', 'c-ext', 'mobile', 'polyglot', 'testing') */
    for (int i = 0; i < SKILL_COUNT; i++) {
        if (strEqualsIgnoreCase(SKILLS[i].shortName, query)) return &SKILLS[i];
    }

    /* 2b. Known common aliases */
    static const struct { const char* a; const char* t; } ALIASES[] = {
        {"torch", "rudy-ai-and-deep-learning"}, {"deeplearning", "rudy-ai-and-deep-learning"},
        {"deep-learning", "rudy-ai-and-deep-learning"}, {"nn", "rudy-ai-and-deep-learning"},
        {"autograd", "rudy-ai-and-deep-learning"}, {"neural", "rudy-ai-and-deep-learning"},
        {"openai", "rudy-ai-and-deep-learning"}, {"llm", "rudy-ai-and-deep-learning"},
        {"serve", "rudy-tooling"},
        {"cloudflare", "rudy-edge"}, {"workers", "rudy-edge"}, {"serverless", "rudy-edge"},
        {"simd", "rudy-perf-engineering"}, {"jit", "rudy-perf-engineering"},
        {"gpu", "rudy-perf-engineering"}, {"benchmark", "rudy-perf-engineering"},
        {"async", "rudy-concurrency"}, {"actor", "rudy-concurrency"},
        {"threads", "rudy-concurrency"}, {"socket", "rudy-concurrency"},
        {"c", "rudy-c-extension-embedding"}, {"embed", "rudy-c-extension-embedding"},
        {"ffi", "rudy-c-extension-embedding"}, {"native", "rudy-c-extension-embedding"},
        {"extension", "rudy-c-extension-embedding"},
        {"flutter", "rudy-mobile-and-crossplatform"}, {"android", "rudy-mobile-and-crossplatform"},
        {"ios", "rudy-mobile-and-crossplatform"}, {"dart", "rudy-mobile-and-crossplatform"},
        {"js", "rudy-polyglot-and-web"}, {"javascript", "rudy-polyglot-and-web"},
        {"react", "rudy-polyglot-and-web"}, {"jsx", "rudy-polyglot-and-web"},
        {"ssr", "rudy-polyglot-and-web"}, {"websocket", "rudy-polyglot-and-web"}, {"web", "rudy-polyglot-and-web"},
        {"test", "rudy-testing-and-benchmarking"}, {"bench", "rudy-testing-and-benchmarking"},
        {"qa", "rudy-testing-and-benchmarking"}, {"unittest", "rudy-testing-and-benchmarking"},
        {"rudy", "rudy-lang"}, {"master", "rudy-lang"}, {"all", "rudy-lang"},
        {"guide", "rudy-lang"}, {"lang", "rudy-lang"}, {"rudylang", "rudy-lang"}
    };
    for (size_t a = 0; a < sizeof(ALIASES)/sizeof(ALIASES[0]); a++) {
        if (strEqualsIgnoreCase(query, ALIASES[a].a)) return findRudySkill(ALIASES[a].t);
    }

    /* 3. Without 'rudy-' prefix match (e.g. 'syntax-fundamentals') */
    for (int i = 0; i < SKILL_COUNT; i++) {
        if (strncmp(SKILLS[i].name, "rudy-", 5) == 0) {
            if (strEqualsIgnoreCase(SKILLS[i].name + 5, query)) return &SKILLS[i];
        }
    }

    /* 4. Substring search in name or title */
    for (int i = 0; i < SKILL_COUNT; i++) {
        if (strContainsIgnoreCase(SKILLS[i].name, query) ||
            strContainsIgnoreCase(SKILLS[i].title, query)) {
            return &SKILLS[i];
        }
    }

    return NULL;
}

static void reportSkillsError(const char* code, const char* category, const char* title,
                              const char* detail, const char* suggestion, const char* remediation) {
    fprintf(stderr, "\nError[%s]: %s: %s\n", code, category, title);
    if (detail && detail[0]) {
        fprintf(stderr, "  = Detail: %s\n", detail);
    }
    if (suggestion && suggestion[0]) {
        fprintf(stderr, "  = Suggestion: Did you mean '%s'?\n", suggestion);
    }
    if (remediation && remediation[0]) {
        fprintf(stderr, "  = AI-Remediation: %s\n", remediation);
    }
    fprintf(stderr, "\n<<<AI_DIAGNOSTIC>>>\n");
    fprintf(stderr, "{\n");
    fprintf(stderr, "  \"category\": \"%s\",\n", category);
    fprintf(stderr, "  \"code\": \"%s\",\n", code);
    fprintf(stderr, "  \"message\": \"%s\",\n", title);
    fprintf(stderr, "  \"detail\": \"%s\",\n", detail ? detail : "");
    fprintf(stderr, "  \"suggestion\": %s%s%s,\n",
            suggestion ? "\"" : "null", suggestion ? suggestion : "", suggestion ? "\"" : "");
    fprintf(stderr, "  \"remediation\": \"%s\"\n", remediation ? remediation : "");
    fprintf(stderr, "}\n");
    fprintf(stderr, "<<<END_AI_DIAGNOSTIC>>>\n\n");
}

static const char* suggestSkillTypo(const char* query) {
    if (!query || strlen(query) == 0) return NULL;
    int bestDist = 4;
    const char* bestMatch = NULL;
    for (int i = 0; i < SKILL_COUNT; i++) {
        int d1 = diagnosticLevenshtein(query, SKILLS[i].shortName);
        int d2 = diagnosticLevenshtein(query, SKILLS[i].name);
        int d = d1 < d2 ? d1 : d2;
        if (d < bestDist) {
            bestDist = d;
            bestMatch = SKILLS[i].shortName;
        }
    }
    return bestMatch;
}

void printSkillsList(void) {
    printf("================================================================================\n");
    printf("                  Rudy AI Agent Skills & Developer References                   \n");
    printf("================================================================================\n");
    printf("Rudy provides %d specialized agent skills covering the language from end to end.\n", SKILL_COUNT);
    printf("Load or read any skill using: rudy skill <name>  (or rudy --skill <name>)\n\n");

    for (int i = 0; i < SKILL_COUNT; i++) {
        const RudySkillInfo* s = &SKILLS[i];
        printf("  [%2d] %-30s (alias: %s)\n", i + 1, s->name, s->shortName);
        printf("       Title   : %s\n", s->title);
        printf("       Summary : %s\n", s->summary);
        printf("       When    : %s\n\n", s->whenToUse);
    }

    printf("--------------------------------------------------------------------------------\n"
           "Usage Examples:\n"
           "  rudy skills                       : Display this skills list\n"
           "  rudy skill hub                    : Read master guide & ecosystem orchestrator\n"
           "  rudy skill syntax                 : Read full Rudy syntax reference\n"
           "  rudy skill concurrency            : Read coroutines, actors, and threads guide\n"
           "  rudy skill stdlib                 : Read complete standard library APIs\n"
           "  rudy skill tooling                : Read CLI commands, build & transpile docs\n"
           "  rudy skill ai                     : Read PyTorch parity, autograd & Neural Assembly docs\n"
           "  rudy skill mobile                 : Read Flutter & Android/iOS embedding guide\n"
           "  rudy skill polyglot               : Read JS/TS, React SSR & WebSocket guide\n"
           "  rudy skill c-ext                  : Read C extensions, C API SDK & GC safety\n"
           "  rudy skills install               : Install all %d AI skills into current project (.agents/skills/)\n"
           "  rudy skills install --examples    : Install AI skills + copy Rudy examples to ./examples/\n"
           "  rudy skills install --rudy-examples: Install AI skills + set examples in ./rudy-examples/\n"
           "  rudy skills examples [path]       : Download or set verified Rudy examples to <path>/examples/\n"
           "  rudy skills rudy-examples [path]  : Download or set verified Rudy examples to <path>/rudy-examples/\n"
           "================================================================================\n", SKILL_COUNT);
}

void printSkillsHelp(void) {
    printf("Rudy AI Agent Skills & Developer References (`rudy skills`):\n\n"
           "Usage:\n"
           "  rudy skills                             : List all %d specialized AI skills with full summaries\n"
           "  rudy skill <name>                       : Display full documentation for a skill\n"
           "  rudy skills install [path] [--examples] : Install all %d skills + AGENTS.md (+ ./examples/)\n"
           "  rudy skills install [path] --rudy-examples : Install all %d skills + set ./rudy-examples/\n"
           "  rudy skills examples [path]             : Set Rudy examples into <path>/examples/\n"
           "  rudy skills rudy-examples [path]        : Set Rudy examples into <path>/rudy-examples/\n"
           "  rudy skills download-examples [path]    : Force download examples from GitHub repository\n\n"
           "Available AI Skills (%d skills covering Rudy end-to-end):\n",
           SKILL_COUNT, SKILL_COUNT, SKILL_COUNT, SKILL_COUNT);
    for (int i = 0; i < SKILL_COUNT; i++) {
        const RudySkillInfo* s = &SKILLS[i];
        printf("  [%2d] %-30s (alias: %-9s) : %s\n", i + 1, s->name, s->shortName, s->title);
    }
    printf("\nCommon Aliases:\n"
           "  hub (rudy), syntax, concurrency (async), perf (simd), stdlib, tooling, internals,\n"
           "  enterprise, edge (workers), ai (torch), c-ext (ffi), mobile (flutter), polyglot (web), testing (bench)\n\n"
           "Examples:\n"
           "  rudy skill hub                          : Read master guide & orchestrator\n"
           "  rudy skill ai                           : Read PyTorch parity, autograd & Neural Assembly guide\n"
           "  rudy skills install --examples          : Install all %d skills + set examples in ./examples/\n"
           "  rudy skills install --rudy-examples     : Install all %d skills + set examples in ./rudy-examples/\n"
           "  rudy skills rudy-examples               : Set Rudy examples directly into ./rudy-examples/\n",
           SKILL_COUNT, SKILL_COUNT);
}

static FILE* openSkillFileEx(const char* skillName, bool forInstall) {
    char path[1024];

    /* For direct inspection, check working directory first */
    if (!forInstall) {
        snprintf(path, sizeof(path), ".agents/skills/%s/SKILL.md", skillName);
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }

#ifdef _WIN32
    char exePath[1024];
    DWORD len = GetModuleFileNameA(NULL, exePath, (DWORD)sizeof(exePath));
    if (len > 0 && len < sizeof(exePath)) {
        char* lastSlash = strrchr(exePath, '\\');
        if (lastSlash) *lastSlash = '\0';
        snprintf(path, sizeof(path), "%s\\.agents\\skills\\%s\\SKILL.md", exePath, skillName);
        FILE* f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s\\..\\..\\.agents\\skills\\%s\\SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s\\..\\.agents\\skills\\%s\\SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
    const char* localApp = getenv("LOCALAPPDATA");
    if (localApp) {
        snprintf(path, sizeof(path), "%s/Programs/rudy/.agents/skills/%s/SKILL.md", localApp, skillName);
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }
#else
    char exePath[1024];
    ssize_t elen = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
    if (elen > 0) {
        exePath[elen] = '\0';
        char* lastSlash = strrchr(exePath, '/');
        if (lastSlash) *lastSlash = '\0';
        snprintf(path, sizeof(path), "%s/.agents/skills/%s/SKILL.md", exePath, skillName);
        FILE* f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/../share/rudy/.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/../../.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
    const char* home = getenv("HOME");
    if (home) {
        snprintf(path, sizeof(path), "%s/.local/share/rudy/.agents/skills/%s/SKILL.md", home, skillName);
        FILE* f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/.agents/skills/%s/SKILL.md", home, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
#endif

    snprintf(path, sizeof(path), "../.agents/skills/%s/SKILL.md", skillName);
    { FILE* f = fopen(path, "rb"); if (f) return f; }
    snprintf(path, sizeof(path), "../../.agents/skills/%s/SKILL.md", skillName);
    { FILE* f = fopen(path, "rb"); if (f) return f; }

    return NULL;
}

#define openSkillFile(name) openSkillFileEx(name, false)
#define openSkillFileForInstall(name) openSkillFileEx(name, true)

static bool makeDirRecursive(const char* dirPath) {
    if (!dirPath || strlen(dirPath) == 0) return true;
    char tmp[1024];
    size_t len = strlen(dirPath);
    if (len >= sizeof(tmp)) return false;
    strncpy(tmp, dirPath, sizeof(tmp));
    tmp[sizeof(tmp) - 1] = '\0';

    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char prev = *p;
            *p = '\0';
            MKDIR(tmp);
            *p = prev;
        }
    }
    MKDIR(tmp);
    return true;
}

static bool copyFile(FILE* src, const char* dstPath) {
    if (!src || !dstPath) return false;
    FILE* dst = fopen(dstPath, "wb");
    if (!dst) return false;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), src)) > 0) {
        fwrite(buf, 1, n, dst);
    }
    fclose(dst);
    return true;
}

static bool writeFallbackSkill(const RudySkillInfo* skill, const char* dstPath) {
    FILE* f = fopen(dstPath, "w");
    if (!f) return false;
    fprintf(f, "---\nname: %s\ndescription: %s\nmetadata:\n  author: RudyCity\n  version: \"%s\"\n  alias: %s\n---\n\n"
               "# %s (`%s`)\n\n## Summary\n%s\n\n## When To Use\n%s\n\n"
               "## Language Reference\nFor comprehensive language reference, run `rudy skills` or `rudy skill %s`.\n",
            skill->name, skill->summary, RUDY_VERSION, skill->shortName,
            skill->title, skill->name, skill->summary, skill->whenToUse, skill->shortName);
    fclose(f);
    return true;
}

static bool generateAgentsMd(const char* targetDir) {
    char agentsPath[1024];
    if (strcmp(targetDir, ".") == 0 || strcmp(targetDir, "./") == 0 || strcmp(targetDir, ".\\") == 0) {
        snprintf(agentsPath, sizeof(agentsPath), "AGENTS.md");
    } else {
        snprintf(agentsPath, sizeof(agentsPath), "%s/AGENTS.md", targetDir);
    }

    FILE* check = fopen(agentsPath, "r");
    if (check != NULL) {
        fclose(check);
        return false;
    }

    FILE* f = fopen(agentsPath, "w");
    if (!f) return false;

    fprintf(f, "# AGENTS.md — RudyLang Development & AI Agent Guidelines\n\n");
    fprintf(f, "This project is built with **Rudy (RudyLang)**, a high-performance Python-compatible programming language.\n\n");
    fprintf(f, "---\n\n");
    fprintf(f, "## 📚 Rudy AI Agent Skills\n\n");
    fprintf(f, "All %d specialized Rudy skills are installed under `.agents/skills/`. Load or inspect them anytime:\n\n", SKILL_COUNT);
    fprintf(f, "| Skill | Alias | Focus Area | When to Use |\n");
    fprintf(f, "|---|---|---|---|\n");
    for (int i = 0; i < SKILL_COUNT; i++) {
        const RudySkillInfo* s = &SKILLS[i];
        fprintf(f, "| `%s` | `%s` | %s | %s |\n", s->name, s->shortName, s->title, s->whenToUse);
    }
    fprintf(f,
        "\nTo read any skill's complete reference from the terminal:\n"
        "```bash\n"
        "rudy skill <alias>      # e.g. rudy skill syntax, rudy skill ai\n"
        "rudy skills             # list all available skills\n"
        "```\n\n---\n\n"
        "## 🧪 Executable Rudy Examples\n\n"
        "Verified Rudy example scripts are available in `examples/` (or `rudy-examples/`):\n"
        "```bash\n"
        "rudy examples/01_hello.rdy                                  # Basic syntax and formatting\n"
        "rudy rudy-examples/01_hello.rdy                             # Or from rudy-examples/\n"
        "rudy examples/27_asyncio_coroutines.rdy                      # AsyncIO coroutines\n"
        "rudy examples/28_actor_model_concurrency.rdy                  # Lock-free actor concurrency\n"
        "rudy examples/121_neural_assembly_inference.rdy              # Neural Assembly (.rasm) inference\n"
        "rudy examples/124_gguf_vs_rmdl_side_by_side_100_questions.rdy # GGUF vs RMDL 100 questions\n"
        "rudy examples/126_tri_benchmark_100_questions.rdy            # Tri-benchmark (GGUF, RMDL, RASM)\n"
        "rudy examples/137_torch_extended_features.rdy                # PyTorch parity, linalg, SIMD math, activations & losses\n"
        "rudy examples/140_gpu_autograd_neural_engine.rdy             # Native CUDA GPU Autograd, Linear, Embedding, RMSNorm & AdamW\n"
        "rudy examples/141_gpu_advanced_neural_architectures.rdy      # GPU LayerNorm, RoPE, Activations, SGD & CrossEntropy\n"
        "rudy examples/142_gpu_sdpa_and_extended_features.rdy        # GPU SDPA, GEMM, HuberLoss, SIMD math & CUDA telemetry\n"
        "rudy examples/143_torch_comprehensive_advanced_suite.rdy    # Comprehensive CV, losses, schedulers, linalg & tensor wrangling\n"
        "rudy examples/144_torch_advanced_frontiers_suite.rdy        # Advanced CUDA AMP, Paged Serving, Vision, Audio FFT & Sparse Tensors\n"
        "rudy examples/145_torch_cutting_edge_frontiers_suite.rdy    # Cutting-edge LLM sampling, Adafactor, PEFT LoRA, GNN, PTQ NF4 & DPO/RLHF\n"
        "rudy examples/146_torch_nextgen_frontiers_suite.rdy         # Next-gen Multimodal CLIP/Whisper, SSM/Mamba/MoD, TP/FSDP/PP, Medusa/Paged INT4 & Safety/Guardrails\n"
        "rudy skills examples                                        # Re-sync examples to ./examples/\n"
        "rudy skills rudy-examples                                   # Re-sync examples to ./rudy-examples/\n"
        "```\n\n---\n\n"
        "## 🚀 Key CLI Commands\n\n"
        "- **Run script:** `rudy main.rdy`\n"
        "- **Format code:** `rudy format src/`\n"
        "- **Build standalone executable:** `rudy build main.rdy -o dist/app.exe`\n"
        "- **Manage dependencies:** `rudy pkg install <package>`\n"
        "- **Run tests:** `rudy test tests/`\n"
        "- **Generative text inference:** `rudy run-model <model.rmdl | model.gguf> --prompt \"Hello\"` *(Direct in-place inference for both RMDL and GGUF with zero conversion and zero disk temp files; optional `--lora <path>` for adapter, `--draft <draft.rmdl>` for speculative decoding)*\n"
        "- **LoRA Direct Model Merger:** `rudy rsi merge --model base.rmdl --lora adapter.lora --out fused.rmdl` *(or GGUF base)*\n"
        "- **LoRA Local Trainer & SVD Extractor:** `rudy train-lora model.rmdl -o adapter.lora` & `rudy svd-lora student.rmdl --teacher teacher.rmdl -o adapter.lora`\n"
        "- **Unified Auto-Detect Converter:** `rudy convert input -o output [options]` *(bridges `.rmdl`, `.gguf`, `.safetensors`, `.onnx`, Apple MLX, and `.lora` <-> PEFT)*\n"
        "- **GGUF to RMDL Converter:** `rudy gguf-to-rmdl input.gguf -o output.rmdl` *(default precision: `q4_k_m` / `k_m`)*\n"
        "- **RMDL to GGUF Converter:** `rudy rmdl-to-gguf input.rmdl -o output.gguf -q q8_0`\n"
        "- **Apple MLX & SafeTensors to RMDL:** `rudy mlx-to-rmdl input.safetensors -o output.rmdl`\n"
        "- **RMDL to SafeTensors Exporter:** `rudy rmdl-to-safetensors model.rmdl -o model.safetensors [-q f16|bf16|f32]`\n"
        "- **RMDL to Apple MLX Exporter:** `rudy rmdl-to-mlx model.rmdl -o mlx_model/ [-q f16|8bit|4bit|f32]`\n"
        "- **ONNX to RMDL & RMDL to ONNX:** `rudy onnx-to-rmdl in.onnx -o out.rmdl` & `rudy rmdl-to-onnx model.rmdl -o model.onnx [--dynamic]`\n"
        "- **Universal Model Loader (`torch.load_model`):** Auto-detects and loads `.rmdl`, `.onnx`, `.safetensors`, Apple MLX directories, and `.gguf` directly in Rudy code (`torch.load_model`, `onnx.load`, `mlx.load`, `safetensors.load`).\n"
        "- **Model Inspector:** `rudy model info <model>` *(universal support for `.onnx`, `.safetensors`, Apple MLX directories, `.gguf`, `.rmdl`)*\n"
        "- **Universal Model Benchmark CLI:** `rudy model bench <model> [--iterations N]` *(format-aware latency, throughput, and hardware telemetry across `.onnx`, `.safetensors`, Apple MLX, `.gguf`, `.rmdl`)*\n"
        "- **Serve OpenAI-compatible API:** `rudy serve <model.gguf | model.rmdl | model.safetensors | mlx_dir/ | model.onnx> [--port 8000] [--gpu-layers 42] [--api-key <token>] [--rate-limit <rpm>] [--no-think]`\n"
        "- **Symmetric Multi-Format Exporter:** `torch.export_model(model, filepath)` *(auto-detects `.onnx`, `.safetensors`, Apple MLX, `.gguf`, and `.rmdl`)*\n"
        "- **Install skills & examples:** `rudy skills install --examples` or `--rudy-examples`\n"
        "- **Download or set examples:** `rudy skills examples` or `rudy skills rudy-examples`\n\n---\n\n"
        "## 🐍 Python Syntax Compatibility Quick Reference\n\n"
        "- **Default arguments:** `def f(x, eps=1e-6):` (100%% supported)\n"
        "- **Ternary expressions:** `x if cond else y` (short-circuiting supported)\n"
        "- **Variadics:** `def f(*args, **kwargs):` (packed to list/dict)\n"
        "- **Keyword calls:** `f(x=10, y=20)` and call unpacking `f(*list_val, **dict_val)`\n"
        "- **Comprehensions:** List `[x for x in seq]`, Dict `{k: v for k, v in items}`, Set `{x for x in seq}`\n"
        "- **Async compound statements:** `async with ctx as c:` and `async for item in stream:`\n"
        "- **Indentation:** 4 spaces, Python block scoping rules.\n"
    );
    fclose(f);
    return true;
}

static bool probeDir(char* out, size_t sz, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(out, sz, fmt, args);
    va_end(args);
#ifdef _WIN32
    struct _stat st;
    return (_stat(out, &st) == 0 && (st.st_mode & _S_IFDIR));
#else
    struct stat st;
    return (stat(out, &st) == 0 && S_ISDIR(st.st_mode));
#endif
}

const char* findRudyExamplesDir(void) {
    static char foundPath[1024];

#ifdef _WIN32
    char exePath[1024];
    DWORD len = GetModuleFileNameA(NULL, exePath, (DWORD)sizeof(exePath));
    if (len > 0 && len < sizeof(exePath)) {
        char* lastSlash = strrchr(exePath, '\\');
        if (lastSlash) *lastSlash = '\0';

        if (probeDir(foundPath, sizeof(foundPath), "%s\\examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s\\rudy-examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s\\..\\..\\examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s\\..\\..\\rudy-examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s\\..\\examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s\\..\\rudy-examples", exePath)) return foundPath;
    }

    const char* localApp = getenv("LOCALAPPDATA");
    if (localApp) {
        if (probeDir(foundPath, sizeof(foundPath), "%s\\Programs\\rudy\\examples", localApp)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s\\Programs\\rudy\\rudy-examples", localApp)) return foundPath;
    }
#else
    char exePath[1024];
    ssize_t len = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
    if (len > 0) {
        exePath[len] = '\0';
        char* lastSlash = strrchr(exePath, '/');
        if (lastSlash) *lastSlash = '\0';

        if (probeDir(foundPath, sizeof(foundPath), "%s/examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s/rudy-examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s/../share/rudy/examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s/../share/rudy/rudy-examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s/../../examples", exePath)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s/../../rudy-examples", exePath)) return foundPath;
    }

    const char* home = getenv("HOME");
    if (home) {
        if (probeDir(foundPath, sizeof(foundPath), "%s/.local/share/rudy/examples", home)) return foundPath;
        if (probeDir(foundPath, sizeof(foundPath), "%s/.local/share/rudy/rudy-examples", home)) return foundPath;
    }
#endif

    if (probeDir(foundPath, sizeof(foundPath), "examples")) return "examples";
    if (probeDir(foundPath, sizeof(foundPath), "rudy-examples")) return "rudy-examples";
    if (probeDir(foundPath, sizeof(foundPath), "..\\examples") || probeDir(foundPath, sizeof(foundPath), "../examples")) return foundPath;
    if (probeDir(foundPath, sizeof(foundPath), "..\\rudy-examples") || probeDir(foundPath, sizeof(foundPath), "../rudy-examples")) return foundPath;
    if (probeDir(foundPath, sizeof(foundPath), "..\\..\\examples") || probeDir(foundPath, sizeof(foundPath), "../../examples")) return foundPath;
    if (probeDir(foundPath, sizeof(foundPath), "..\\..\\rudy-examples") || probeDir(foundPath, sizeof(foundPath), "../../rudy-examples")) return foundPath;

    return NULL;
}

typedef struct {
    const char* filename;
    const char* content;
} EmbeddedExample;

static const EmbeddedExample EMBEDDED_EXAMPLES[] = {
    { "01_hello.rdy", "# 01_hello.rdy\nprint(\"Hello, Rudy World!\")\nuser = \"Developer\"\nprint(f\"Welcome to Rudy, {user}!\")\n" },
    { "02_control_flow.rdy", "# 02_control_flow.rdy\nfor n in [1, 2, 3, 4]:\n    print(f\"{n} is even\" if n % 2 == 0 else f\"{n} is odd\")\n" },
    { "03_functions.rdy", "# 03_functions.rdy\ndef greet(name, greeting=\"Hello\"):\n    return f\"{greeting}, {name}!\"\nprint(greet(\"Rudy\"))\n" },
    { "04_data_structures.rdy", "# 04_data_structures.rdy\nsquares = [x * x for x in range(6)]\nprint(\"Squares:\", squares)\n" },
    { "07_oop_classes.rdy", "# 07_oop_classes.rdy\nclass Vector:\n    def __init__(self, x, y):\n        self.x = x\n        self.y = y\nv = Vector(3, 4)\nprint(f\"Vector: {v.x}, {v.y}\")\n" },
    { "27_asyncio_coroutines.rdy", "# 27_asyncio_coroutines.rdy\nimport asyncio\nasync def main():\n    print(\"Async coroutine running\")\nasyncio.run(main())\n" },
    { "137_torch_extended_features.rdy", "# 137_torch_extended_features.rdy\nimport torch\nimport torch.linalg\nt = torch.tensor([1.0, 4.0, 9.0, 16.0])\nprint(\"Rsqrt:\", t.rsqrt())\nprint(\"Square:\", t.square())\nprint(\"Norm:\", torch.linalg.norm(t))\n" },
    { "150_rust_like_result_option.rdy", "# 150_rust_like_result_option.rdy\ndef safe_div(a, b):\n    if b == 0:\n        return Err(\"division by zero\")\n    return Ok(a / b)\nres = safe_div(10, 2)\nprint(\"Result:\", res.unwrap())\n" }
};
static const int EMBEDDED_EXAMPLE_COUNT = (int)(sizeof(EMBEDDED_EXAMPLES) / sizeof(EMBEDDED_EXAMPLES[0]));

static bool endsWithDirName(const char* str, const char* name) {
    if (!str || !name) return false;
    size_t len = strlen(str);
    while (len > 0 && (str[len - 1] == '/' || str[len - 1] == '\\')) len--;
    size_t nlen = strlen(name);
    if (len < nlen) return false;
    if (strncmp(str + len - nlen, name, nlen) != 0) return false;
    return (len == nlen || str[len - nlen - 1] == '/' || str[len - nlen - 1] == '\\');
}

int setExamplesToProjectEx(const char* targetDir, bool forceDownload, bool asRudyExamples) {
    if (!targetDir || strlen(targetDir) == 0) targetDir = ".";

    const char* defaultFolderName = asRudyExamples ? "rudy-examples" : "examples";
    char dstExamplesDir[1024];
    if (endsWithDirName(targetDir, "rudy-examples") || endsWithDirName(targetDir, "examples")) {
        snprintf(dstExamplesDir, sizeof(dstExamplesDir), "%s", targetDir);
        size_t dlen = strlen(dstExamplesDir);
        while (dlen > 0 && (dstExamplesDir[dlen - 1] == '/' || dstExamplesDir[dlen - 1] == '\\')) {
            dstExamplesDir[--dlen] = '\0';
        }
    } else if (strcmp(targetDir, ".") == 0 || strcmp(targetDir, "./") == 0 || strcmp(targetDir, ".\\") == 0) {
        snprintf(dstExamplesDir, sizeof(dstExamplesDir), "%s", defaultFolderName);
    } else {
        snprintf(dstExamplesDir, sizeof(dstExamplesDir), "%s/%s", targetDir, defaultFolderName);
    }

    if (!makeDirRecursive(dstExamplesDir)) {
        char detail[512];
        snprintf(detail, sizeof(detail), "Failed to create examples directory '%s'. Check filesystem write permissions.", dstExamplesDir);
        reportSkillsError("E0803", "SkillInstallError", "Cannot create examples directory",
                          detail, NULL, "Ensure write permission to target path or run with a writable directory.");
        return 1;
    }

    int copied = 0;
    const char* srcDir = findRudyExamplesDir();

    if (!forceDownload && srcDir != NULL) {
        bool isSame = false;
#ifdef _WIN32
        char fullSrc[1024] = {0};
        char fullDst[1024] = {0};
        _fullpath(fullSrc, srcDir, sizeof(fullSrc));
        _fullpath(fullDst, dstExamplesDir, sizeof(fullDst));
        if (fullSrc[0] && fullDst[0] && _stricmp(fullSrc, fullDst) == 0) {
            isSame = true;
        }
#else
        char* fullSrc = realpath(srcDir, NULL);
        char* fullDst = realpath(dstExamplesDir, NULL);
        if (fullSrc != NULL && fullDst != NULL && strcmp(fullSrc, fullDst) == 0) {
            isSame = true;
        }
        free(fullSrc);
        free(fullDst);
#endif
        if (isSame) {
            printf("  [✓] Verified Rudy examples already present at '%s'.\n", dstExamplesDir);
            return 0;
        }

#ifdef _WIN32
        char searchPattern[1024];
        snprintf(searchPattern, sizeof(searchPattern), "%s\\*.*", srcDir);
        WIN32_FIND_DATAA fd;
        HANDLE hFind = FindFirstFileA(searchPattern, &fd);
        if (hFind != INVALID_HANDLE_VALUE) {
            do {
                if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                char srcFile[1024];
                char dstFile[1024];
                snprintf(srcFile, sizeof(srcFile), "%s\\%s", srcDir, fd.cFileName);
                snprintf(dstFile, sizeof(dstFile), "%s\\%s", dstExamplesDir, fd.cFileName);
                FILE* sf = fopen(srcFile, "rb");
                if (sf) {
                    if (copyFile(sf, dstFile)) copied++;
                    fclose(sf);
                }
            } while (FindNextFileA(hFind, &fd));
            FindClose(hFind);
        }
#else
        DIR* dir = opendir(srcDir);
        if (dir) {
            struct dirent* entry;
            while ((entry = readdir(dir)) != NULL) {
                if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;
                char srcFile[1024];
                char dstFile[1024];
                snprintf(srcFile, sizeof(srcFile), "%s/%s", srcDir, entry->d_name);
                struct stat st;
                if (stat(srcFile, &st) == 0 && S_ISREG(st.st_mode)) {
                    snprintf(dstFile, sizeof(dstFile), "%s/%s", dstExamplesDir, entry->d_name);
                    FILE* sf = fopen(srcFile, "rb");
                    if (sf) {
                        if (copyFile(sf, dstFile)) copied++;
                        fclose(sf);
                    }
                }
            }
            closedir(dir);
        }
#endif
        if (copied > 0) {
            printf("  [✓] Successfully set %d Rudy examples from '%s' -> %s/\n", copied, srcDir, dstExamplesDir);
            return 0;
        }
    }

    printf("  [i] Local examples tree not found or download requested. Fetching/scaffolding examples -> %s/\n", dstExamplesDir);

    int downloaded = 0;
    static const char* REMOTE_EXAMPLES[] = {
        "01_hello.rdy", "02_control_flow.rdy", "03_functions.rdy",
        "04_data_structures.rdy", "05_file_io.rdy", "06_algorithms.rdy",
        "07_oop_classes.rdy", "08_fstrings_comprehensions.rdy",
        "15_networking_http.rdy", "27_asyncio_coroutines.rdy",
        "28_actor_model_concurrency.rdy", "34_simd_vectors_jwt_and_interactive_gui.rdy",
        "121_neural_assembly_inference.rdy", "124_gguf_vs_rmdl_side_by_side_100_questions.rdy",
        "126_tri_benchmark_100_questions.rdy", "137_torch_extended_features.rdy",
        "140_gpu_autograd_neural_engine.rdy", "141_gpu_advanced_neural_architectures.rdy",
        "142_gpu_sdpa_and_extended_features.rdy", "143_torch_comprehensive_advanced_suite.rdy",
        "144_torch_advanced_frontiers_suite.rdy", "145_torch_cutting_edge_frontiers_suite.rdy",
        "146_torch_nextgen_frontiers_suite.rdy", "147_five_pillar_model_compression.rdy",
        "148_uniform_stride_pruning_and_teacher_rsi.rdy", "149_ste_ternary_and_dendritic_bridge.rdy",
        "150_dendritic_injection_and_soft_distillation.rdy", "150_rust_like_result_option.rdy"
    };
    int remoteCount = (int)(sizeof(REMOTE_EXAMPLES) / sizeof(REMOTE_EXAMPLES[0]));

    for (int i = 0; i < remoteCount; i++) {
        char dstPath[1024];
        snprintf(dstPath, sizeof(dstPath), "%s/%s", dstExamplesDir, REMOTE_EXAMPLES[i]);
        char cmd[2048];
#ifdef _WIN32
        snprintf(cmd, sizeof(cmd), "curl -sSL --fail \"https://raw.githubusercontent.com/RudyCity/rudy-lang/main/examples/%s\" -o \"%s\" 2>NUL",
                 REMOTE_EXAMPLES[i], dstPath);
#else
        snprintf(cmd, sizeof(cmd), "curl -sSL --fail \"https://raw.githubusercontent.com/RudyCity/rudy-lang/main/examples/%s\" -o \"%s\" 2>/dev/null",
                 REMOTE_EXAMPLES[i], dstPath);
#endif
        int rc = system(cmd);
        if (rc == 0) {
            FILE* verify = fopen(dstPath, "rb");
            if (verify) {
                fseek(verify, 0, SEEK_END);
                long sz = ftell(verify);
                fclose(verify);
                if (sz > 0) downloaded++;
            }
        }
    }

    if (downloaded > 0) {
        printf("  [✓] Downloaded %d verified Rudy examples from GitHub repository -> %s/\n", downloaded, dstExamplesDir);
        return 0;
    }

    int scaffolded = 0;
    for (int i = 0; i < EMBEDDED_EXAMPLE_COUNT; i++) {
        char dstPath[1024];
        snprintf(dstPath, sizeof(dstPath), "%s/%s", dstExamplesDir, EMBEDDED_EXAMPLES[i].filename);
        FILE* ef = fopen(dstPath, "w");
        if (ef) {
            fputs(EMBEDDED_EXAMPLES[i].content, ef);
            fclose(ef);
            scaffolded++;
        }
    }

    if (scaffolded > 0) {
        printf("  [✓] Scaffolded %d verified core Rudy examples into %s/\n", scaffolded, dstExamplesDir);
        return 0;
    }

    reportSkillsError("E0804", "ExampleSyncError", "Failed to set or download examples",
                      "Neither local examples nor remote repository files could be written.",
                      NULL, "Verify network connectivity or check directory permissions for examples.");
    return 1;
}

int setExamplesToProject(const char* targetDir, bool forceDownload) {
    return setExamplesToProjectEx(targetDir, forceDownload, false);
}

int downloadExamplesToProject(const char* targetDir) {
    return setExamplesToProjectEx(targetDir, true, false);
}

int installSkillToProject(const char* skillQuery, const char* targetDir) {
    if (!targetDir || strlen(targetDir) == 0) targetDir = ".";

    const RudySkillInfo* skill = findRudySkill(skillQuery);
    if (!skill) {
        const char* sugg = suggestSkillTypo(skillQuery);
        char detail[256];
        snprintf(detail, sizeof(detail), "Skill query '%s' does not match any of the %d registered skills.", skillQuery, SKILL_COUNT);
        reportSkillsError("E0801", "SkillNotFoundError", "Unknown skill requested",
                          detail, sugg, "Run 'rudy skills' to list all 14 skills or 'rudy skill syntax'.");
        return 1;
    }

    char skillDir[1024];
    char dstFile[1024];
    if (strcmp(targetDir, ".") == 0 || strcmp(targetDir, "./") == 0 || strcmp(targetDir, ".\\") == 0) {
        snprintf(skillDir, sizeof(skillDir), ".agents/skills/%s", skill->name);
        snprintf(dstFile, sizeof(dstFile), ".agents/skills/%s/SKILL.md", skill->name);
    } else {
        snprintf(skillDir, sizeof(skillDir), "%s/.agents/skills/%s", targetDir, skill->name);
        snprintf(dstFile, sizeof(dstFile), "%s/.agents/skills/%s/SKILL.md", targetDir, skill->name);
    }

    if (!makeDirRecursive(skillDir)) {
        char detail[512];
        snprintf(detail, sizeof(detail), "Could not create target directory '%s'. Check filesystem write permissions.", skillDir);
        reportSkillsError("E0803", "SkillInstallError", "Directory creation failed",
                          detail, NULL, "Ensure the destination path is writable or choose an alternative directory.");
        return 1;
    }

    FILE* src = openSkillFileForInstall(skill->name);
    if (src != NULL) {
        if (copyFile(src, dstFile)) {
            fclose(src);
            printf("  [✓] Installed skill '%s' -> %s\n", skill->name, dstFile);
            return 0;
        }
        fclose(src);
    }

    if (writeFallbackSkill(skill, dstFile)) {
        printf("  [✓] Scaffolded skill '%s' -> %s\n", skill->name, dstFile);
        return 0;
    }

    char detail[512];
    snprintf(detail, sizeof(detail), "Failed to write skill file '%s'.", dstFile);
    reportSkillsError("E0803", "SkillInstallError", "Skill file write failed",
                      detail, NULL, "Check disk space and filesystem write permissions for target project.");
    return 1;
}

int installAllSkillsToProject(const char* targetDir) {
    if (!targetDir || strlen(targetDir) == 0) targetDir = ".";

    printf("================================================================================\n"
           "                  Installing Rudy AI Skills -> %s/.agents/skills/              \n"
           "================================================================================\n", targetDir);

    int installed = 0;
    for (int i = 0; i < SKILL_COUNT; i++) {
        if (installSkillToProject(SKILLS[i].name, targetDir) == 0) installed++;
    }

    if (generateAgentsMd(targetDir)) {
        char ap[1024];
        if (strcmp(targetDir, ".") == 0 || strcmp(targetDir, "./") == 0 || strcmp(targetDir, ".\\") == 0) {
            snprintf(ap, sizeof(ap), "AGENTS.md");
        } else {
            snprintf(ap, sizeof(ap), "%s/AGENTS.md", targetDir);
        }
        printf("\n  [✓] Created AI agent workflow guide -> %s\n", ap);
    }

    printf("\n--------------------------------------------------------------------------------\n"
           "Successfully installed %d of %d Rudy AI skills into '%s/.agents/skills/'.\n"
           "AI coding assistants (Cursor, Claude, Antigravity, Copilot) will now automatically\n"
           "recognize Rudy syntax, stdlib APIs, concurrency models, and project workflows!\n"
           "  [Tip] Run 'rudy skills install --examples' or 'rudy skills install --rudy-examples' to\n"
           "        copy verified Rudy example scripts directly into '%s/examples/' or '%s/rudy-examples/'.\n"
           "================================================================================\n",
           installed, SKILL_COUNT, targetDir, targetDir, targetDir);

    return (installed == SKILL_COUNT) ? 0 : 1;
}

int printSkillContent(const char* skillQuery) {
    const RudySkillInfo* skill = findRudySkill(skillQuery);
    if (!skill) {
        const char* sugg = suggestSkillTypo(skillQuery);
        char detail[256];
        snprintf(detail, sizeof(detail), "Skill '%s' is not registered. Total registered skills: %d.", skillQuery, SKILL_COUNT);
        reportSkillsError("E0801", "SkillNotFoundError", "Unknown skill requested",
                          detail, sugg, "Run 'rudy skills' to list all 14 skills, or specify a valid alias like 'syntax' or 'hub'.");
        return 1;
    }

    FILE* f = openSkillFile(skill->name);
    if (f != NULL) {
        char buffer[4096];
        size_t n;
        while ((n = fread(buffer, 1, sizeof(buffer), f)) > 0) {
            fwrite(buffer, 1, n, stdout);
        }
        fclose(f);
        return 0;
    }

    /* Fallback embedded documentation if .agents directory is not on disk */
    printf("# Skill: %s\n\n**Name:** `%s` (alias: `%s`)\n\n## Summary\n%s\n\n## When To Use\n%s\n\n"
           "## Note for AI Agents\nFull documentation: `.agents/skills/%s/SKILL.md`\n"
           "Run 'rudy skills' to view all available skills in RudyLang.\n",
           skill->title, skill->name, skill->shortName, skill->summary, skill->whenToUse, skill->name);
    return 0;
}

int handleSkillsCommand(int argc, const char* argv[]) {
    if (argc < 2) {
        printSkillsList();
        return 0;
    }

    const char* cmd = argv[1];

    /* Top-level invocations like `rudy examples` or `rudy rudy-examples` */
    if (strcmp(cmd, "examples") == 0 || strcmp(cmd, "rudy-examples") == 0) {
        const char* targetPath = ".";
        bool forceDownload = false;
        bool asRudyExamples = (strcmp(cmd, "rudy-examples") == 0);
        for (int i = 2; i < argc; i++) {
            if (strcmp(argv[i], "--download") == 0 || strcmp(argv[i], "-d") == 0) {
                forceDownload = true;
            } else if (strcmp(argv[i], "--rudy-examples") == 0 || strcmp(argv[i], "-re") == 0) {
                asRudyExamples = true;
            } else if (strcmp(argv[i], "--examples") == 0) {
                asRudyExamples = false;
            } else {
                targetPath = argv[i];
            }
        }
        return setExamplesToProjectEx(targetPath, forceDownload, asRudyExamples);
    }

    if (argc <= 2) {
        printSkillsList();
        return 0;
    }

    const char* arg = argv[2];
    if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0 || strcmp(arg, "help") == 0) {
        printSkillsHelp();
        return 0;
    }

    if (strcmp(arg, "list") == 0 || strcmp(arg, "--list") == 0 || strcmp(arg, "-l") == 0) {
        printSkillsList();
        return 0;
    }

    if (strcmp(arg, "install") == 0 || strcmp(arg, "add") == 0 || strcmp(arg, "init") == 0 || strcmp(arg, "setup") == 0) {
        const char* targetSkill = NULL;
        const char* targetPath = ".";
        bool withExamples = false;
        bool forceDownload = false;
        bool asRudyExamples = false;

        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--examples") == 0 || strcmp(argv[i], "-e") == 0 || strcmp(argv[i], "--with-examples") == 0) {
                withExamples = true;
            } else if (strcmp(argv[i], "--rudy-examples") == 0 || strcmp(argv[i], "-re") == 0 || strcmp(argv[i], "--with-rudy-examples") == 0) {
                withExamples = true;
                asRudyExamples = true;
            } else if (strcmp(argv[i], "--download") == 0 || strcmp(argv[i], "--download-examples") == 0) {
                withExamples = true;
                forceDownload = true;
            } else if (targetSkill == NULL && (findRudySkill(argv[i]) != NULL || strcmp(argv[i], "all") == 0)) {
                targetSkill = argv[i];
            } else {
                targetPath = argv[i];
            }
        }

        int status = 0;
        if (targetSkill == NULL || strcmp(targetSkill, "all") == 0) {
            status = installAllSkillsToProject(targetPath);
        } else {
            status = installSkillToProject(targetSkill, targetPath);
        }

        if (status == 0 && withExamples) {
            setExamplesToProjectEx(targetPath, forceDownload, asRudyExamples);
        }
        return status;
    }

    if (strcmp(arg, "examples") == 0 || strcmp(arg, "example") == 0 ||
        strcmp(arg, "rudy-examples") == 0 || strcmp(arg, "rudy-example") == 0 ||
        strcmp(arg, "set-examples") == 0 || strcmp(arg, "set-rudy-examples") == 0 ||
        strcmp(arg, "download-examples") == 0) {
        const char* targetPath = ".";
        bool forceDownload = (strcmp(arg, "download-examples") == 0);
        bool asRudyExamples = (strstr(arg, "rudy-example") != NULL);
        for (int i = 3; i < argc; i++) {
            if (strcmp(argv[i], "--download") == 0 || strcmp(argv[i], "-d") == 0) {
                forceDownload = true;
            } else if (strcmp(argv[i], "--rudy-examples") == 0 || strcmp(argv[i], "-re") == 0) {
                asRudyExamples = true;
            } else if (strcmp(argv[i], "--examples") == 0) {
                asRudyExamples = false;
            } else {
                targetPath = argv[i];
            }
        }
        return setExamplesToProjectEx(targetPath, forceDownload, asRudyExamples);
    }

    if (strcmp(arg, "read") == 0 || strcmp(arg, "show") == 0 || strcmp(arg, "get") == 0) {
        if (argc < 4) {
            reportSkillsError("E0801", "SkillArgumentError", "Missing skill name for 'read' command",
                              "Usage: rudy skills read <skill-name>", NULL,
                              "Provide a valid skill name or alias, e.g. 'rudy skills read syntax'.");
            return 1;
        }
        return printSkillContent(argv[3]);
    }

    /* Direct query e.g. `rudy skills syntax` or `rudy skill rudy-concurrency` */
    return printSkillContent(arg);
}
