#include "rudy/skills_cli.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#define MKDIR(path) _mkdir(path)
#else
#include <unistd.h>
#define MKDIR(path) mkdir(path, 0755)
#endif

static const RudySkillInfo SKILLS[] = {
    {
        "rudy-syntax-fundamentals",
        "syntax",
        "Rudy Syntax Fundamentals",
        "Core syntax, types (int, float, str, bool, list, dict, set, tuple), control flow, "
        "functions, OOP classes, exception hierarchy, multi-clause try/except/else/finally, "
        "PEP 678 notes, @property, non-literal defaults, comprehensions, match/case, unpacking.",
        "When writing, reviewing, or refactoring Rudy (.rdy) source code, or when you need "
        "to understand language syntax, semantics, and idioms."
    },
    {
        "rudy-concurrency",
        "concurrency",
        "Concurrency, AsyncIO & Actor Model",
        "asyncio coroutines, event loop, async with/for, lock-free isolated actor model (spawn, "
        "send, recv), OS-level threading, Mutex/Semaphore locks, socket networking, HTTP client/server.",
        "When building async I/O services, multi-threaded pipelines, message-passing actor systems, "
        "or high-concurrency network servers."
    },
    {
        "rudy-perf-engineering",
        "perf",
        "Performance Engineering & Hardware Acceleration",
        "Tier-2 optimizing JIT, CUDA GPU compute, SIMD 256-bit vectorization, multi-byte super-instructions, "
        "generational GC (Gen 0 nursery / Gen 1 tenured), write barriers, and --profile opcode analysis.",
        "When optimizing numerical algorithms, matrix multiplication, GC latency, or low-level runtime speed."
    },
    {
        "rudy-stdlib",
        "stdlib",
        "Standard Library Reference",
        "Complete module APIs for math, json, os, sys (exc_info), time, random, hashlib, sqlite3, "
        "traceback, unittest (TestCase & runner), url (RFC 3986), glob, re, argparse, base64, csv, socket, http.",
        "When looking up standard library APIs, file I/O operations, cryptographic functions, "
        "database persistence, command-line arguments, or regular expressions."
    },
    {
        "rudy-tooling",
        "tooling",
        "Rudy CLI Tooling & Workflows",
        "Unified CLI commands: run, build (.exe), transpile (C11/WASM), format, test (unittest runner), "
        "doctor (toolchain diagnostics), skills (AI agent skills), pkg, dev, rdb debugger, and REPL.",
        "When managing Rudy projects, packaging binaries, formatting code, managing dependencies, "
        "or setting up build automation."
    },
    {
        "rudy-internals",
        "internals",
        "Compiler & Virtual Machine Internals",
        "Pratt expression parser, AST statement parsing, bytecode emission, call frame stack, "
        "dispatch loop, mark-and-sweep GC with write barriers, object tagged union, and C extension embedding.",
        "When contributing to Rudy source code, adding new opcodes, extending the C runtime engine, "
        "or debugging VM internals."
    },
    {
        "rudy-enterprise",
        "enterprise",
        "Enterprise Distributed Systems",
        "OpenTelemetry distributed tracing (W3C traceparent), Prometheus metrics, RFC 7519 HMAC-SHA256 JWT, "
        "RBAC permissions, hash-chained audit logging, FIFO ring-buffer queues with DLQ, and Redlock mutex.",
        "When implementing production-grade observability, microservice resilience, rate limiting, "
        "distributed caching, or enterprise security."
    },
    {
        "rudy-edge",
        "edge",
        "Serverless Edge & Cloudflare Workers",
        "Cloudflare Workers runtime, Edge KV, D1 SQL database, R2 object storage, Vectorize vector DB, "
        "Workers AI inference, Queues, Cron triggers, SSE streaming, Durable Objects, and Hyperdrive.",
        "When building edge functions, serverless microservices, CDN edge caching, or Cloudflare Workers."
    },
    {
        "rudy-ai-and-deep-learning",
        "ai",
        "AI, Deep Learning & Neural Assembly",
        "PyTorch native parity (torch), autograd differentiation with SIMD AVX2 acceleration, "
        "neural layers (Linear, Conv2d, LayerNorm, SiLU, Attention), loss functions (MSE, BCEWithLogits, "
        "CrossEntropy), GGUF LLM inference, 1-bit BitNet ternary quantization, semantic AST embedding "
        "(ast_embed), autonomous in-memory E2E testing (e2e), and Neural Assembly (.rasm) AOT compilation & training.",
        "When designing or training neural models, running local LLMs, compiling models to assembly, "
        "or building autonomous AI testing pipelines."
    },
    {
        "rudy-c-extension-embedding",
        "c-ext",
        "Native C Extensions & Host Embedding",
        "Native C API SDK (include/rudy/), NativeFn signature, registerBuiltin() module registration, "
        "C data type conversions (Value tagged union, Obj*), GC safety discipline (push(OBJ_VAL(x))), "
        "and embedding Rudy interpreter into host C/C++ applications.",
        "When writing native C extension modules, interfacing with C libraries, or embedding Rudy "
        "into existing C/C++ games or desktop engines."
    },
    {
        "rudy-mobile-and-crossplatform",
        "mobile",
        "Mobile (Android/iOS) & Flutter Integration",
        "Flutter Engine embedder & 2-way platform channels (import flutter), embedding Rudy runtime in "
        "Android via NDK/JNI, embedding in iOS via Swift/Objective-C frameworks, mobile lifecycle management, "
        "thread safety, and cross-platform build pipelines.",
        "When building or deploying mobile applications on Android or iOS, or integrating Rudy logic "
        "with Flutter / Dart user interfaces."
    },
    {
        "rudy-polyglot-and-web",
        "polyglot",
        "Polyglot Web, JS/TS, React SSR & WebSocket",
        "Polyglot JavaScript/TypeScript engine (import js, QuickJS-NG/V8), React JSX VDOM parsing, "
        "SSR (render_to_string), Node.js module shims (fs, path, events), RFC 6455 WebSocket Server "
        "(import websocket), WebGPU compute backend, WebAssembly engine (import wasm), and Native 2D GUI.",
        "When executing JS/TS within Rudy, rendering React SSR on the server, building real-time WebSocket "
        "applications, or creating canvas GUI desktop windows."
    },
    {
        "rudy-testing-and-benchmarking",
        "testing",
        "Testing, Benchmarking & QA Engineering",
        "Native unittest module (TestCase & runner), 200 C unit test suites (tests/test_runner.c), "
        "micro-benchmark suites (benchmarks/*.rdy), ASan/Valgrind memory leak verification, "
        "and automated CI test pipelines.",
        "When writing unit tests in Rudy (.rdy), executing core regression test suites, running "
        "performance micro-benchmarks, or validating memory safety."
    },
    {
        "rudy-lang",
        "hub",
        "RudyLang Master Guide & Orchestrator",
        "Master overview and orchestrator for the entire Rudy ecosystem, 14 specialized skills map, "
        "architecture standards, mandatory 6-step AGENTS.md workflow, standard library cheatsheet, "
        "and cross-domain navigation.",
        "When needing a high-level architectural overview of RudyLang, navigating the skill ecosystem, "
        "or orchestrating multi-domain development tasks."
    }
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
    if (strEqualsIgnoreCase(query, "torch") || strEqualsIgnoreCase(query, "deeplearning") ||
        strEqualsIgnoreCase(query, "deep-learning") || strEqualsIgnoreCase(query, "nn") ||
        strEqualsIgnoreCase(query, "autograd") || strEqualsIgnoreCase(query, "neural")) {
        return findRudySkill("rudy-ai-and-deep-learning");
    }
    if (strEqualsIgnoreCase(query, "cloudflare") || strEqualsIgnoreCase(query, "workers") ||
        strEqualsIgnoreCase(query, "serverless")) {
        return findRudySkill("rudy-edge");
    }
    if (strEqualsIgnoreCase(query, "simd") || strEqualsIgnoreCase(query, "jit") ||
        strEqualsIgnoreCase(query, "gpu") || strEqualsIgnoreCase(query, "benchmark")) {
        return findRudySkill("rudy-perf-engineering");
    }
    if (strEqualsIgnoreCase(query, "async") || strEqualsIgnoreCase(query, "actor") ||
        strEqualsIgnoreCase(query, "threads") || strEqualsIgnoreCase(query, "socket")) {
        return findRudySkill("rudy-concurrency");
    }
    if (strEqualsIgnoreCase(query, "c") || strEqualsIgnoreCase(query, "embed") ||
        strEqualsIgnoreCase(query, "ffi") || strEqualsIgnoreCase(query, "native") ||
        strEqualsIgnoreCase(query, "extension")) {
        return findRudySkill("rudy-c-extension-embedding");
    }
    if (strEqualsIgnoreCase(query, "flutter") || strEqualsIgnoreCase(query, "android") ||
        strEqualsIgnoreCase(query, "ios") || strEqualsIgnoreCase(query, "dart")) {
        return findRudySkill("rudy-mobile-and-crossplatform");
    }
    if (strEqualsIgnoreCase(query, "js") || strEqualsIgnoreCase(query, "javascript") ||
        strEqualsIgnoreCase(query, "react") || strEqualsIgnoreCase(query, "jsx") ||
        strEqualsIgnoreCase(query, "ssr") || strEqualsIgnoreCase(query, "websocket") ||
        strEqualsIgnoreCase(query, "web")) {
        return findRudySkill("rudy-polyglot-and-web");
    }
    if (strEqualsIgnoreCase(query, "test") || strEqualsIgnoreCase(query, "bench") ||
        strEqualsIgnoreCase(query, "qa") || strEqualsIgnoreCase(query, "unittest")) {
        return findRudySkill("rudy-testing-and-benchmarking");
    }
    if (strEqualsIgnoreCase(query, "rudy") || strEqualsIgnoreCase(query, "master") ||
        strEqualsIgnoreCase(query, "all") || strEqualsIgnoreCase(query, "guide") ||
        strEqualsIgnoreCase(query, "lang") || strEqualsIgnoreCase(query, "rudylang")) {
        return findRudySkill("rudy-lang");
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

    printf("--------------------------------------------------------------------------------\n");
    printf("Usage Examples:\n");
    printf("  rudy skills                       : Display this skills list\n");
    printf("  rudy skill hub                    : Read master guide & ecosystem orchestrator\n");
    printf("  rudy skill syntax                 : Read full Rudy syntax reference\n");
    printf("  rudy skill concurrency            : Read coroutines, actors, and threads guide\n");
    printf("  rudy skill stdlib                 : Read complete standard library APIs\n");
    printf("  rudy skill tooling                : Read CLI commands, build & transpile docs\n");
    printf("  rudy skill ai                     : Read PyTorch parity, autograd & Neural Assembly docs\n");
    printf("  rudy skill mobile                 : Read Flutter & Android/iOS embedding guide\n");
    printf("  rudy skill polyglot               : Read JS/TS, React SSR & WebSocket guide\n");
    printf("  rudy skill c-ext                  : Read C extensions, C API SDK & GC safety\n");
    printf("  rudy skills install               : Install all %d AI skills into current project (.agents/skills/)\n", SKILL_COUNT);
    printf("  rudy skills install ./my-project  : Install all %d AI skills into target project\n", SKILL_COUNT);
    printf("  rudy skills install syntax        : Install specific skill into current project\n");
    printf("================================================================================\n");
}

void printSkillsHelp(void) {
    printf("Rudy AI Agent Skills & Developer References (`rudy skills`):\n\n");
    printf("Usage:\n");
    printf("  rudy skills                       : List all %d specialized AI skills with full summaries\n", SKILL_COUNT);
    printf("  rudy skill <name>                 : Display full documentation for a skill (or rudy --skill <name>)\n");
    printf("  rudy skills install [path]        : Install all %d skills + AGENTS.md into project (.agents/skills/)\n", SKILL_COUNT);
    printf("  rudy skills install <skill> [path]: Install a specific skill into target project\n");
    printf("  rudy skills init [path]           : Initialize Rudy AI skills in a project\n\n");
    printf("Available AI Skills (%d skills covering Rudy end-to-end):\n", SKILL_COUNT);
    for (int i = 0; i < SKILL_COUNT; i++) {
        const RudySkillInfo* s = &SKILLS[i];
        printf("  [%2d] %-30s (alias: %-9s) : %s\n", i + 1, s->name, s->shortName, s->title);
    }
    printf("\nCommon Aliases:\n");
    printf("  hub (rudy), syntax, concurrency (async), perf (simd), stdlib, tooling, internals,\n");
    printf("  enterprise, edge (workers), ai (torch), c-ext (ffi), mobile (flutter), polyglot (web), testing (bench)\n\n");
    printf("Examples:\n");
    printf("  rudy skill hub                    : Read master guide & orchestrator\n");
    printf("  rudy skill ai                     : Read PyTorch parity, autograd & Neural Assembly guide\n");
    printf("  rudy skill mobile                 : Read Flutter Engine & mobile embedding guide\n");
    printf("  rudy skill polyglot               : Read JS/TS engine, React SSR & WebSocket guide\n");
    printf("  rudy skill c-ext                  : Read C extensions, C API SDK & GC safety guide\n");
    printf("  rudy skill testing                : Read unittest, test runner & benchmark guide\n");
    printf("  rudy skills install               : Install all %d skills into ./.agents/skills/\n", SKILL_COUNT);
}

static FILE* openSkillFile(const char* skillName) {
    char path[1024];

    /* 1. Direct path from working directory */
    snprintf(path, sizeof(path), ".agents/skills/%s/SKILL.md", skillName);
    FILE* f = fopen(path, "rb");
    if (f) return f;

    /* 2. One level up */
    snprintf(path, sizeof(path), "../.agents/skills/%s/SKILL.md", skillName);
    f = fopen(path, "rb");
    if (f) return f;

    /* 3. Two levels up (typical if running from build/Release) */
    snprintf(path, sizeof(path), "../../.agents/skills/%s/SKILL.md", skillName);
    f = fopen(path, "rb");
    if (f) return f;

#ifdef _WIN32
    /* 4. Relative to executable path on Windows */
    char exePath[1024];
    DWORD len = GetModuleFileNameA(NULL, exePath, (DWORD)sizeof(exePath));
    if (len > 0 && len < sizeof(exePath)) {
        char* lastSlash = strrchr(exePath, '\\');
        if (lastSlash) *lastSlash = '\0';
        snprintf(path, sizeof(path), "%s/.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/../../.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/../.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
    const char* localApp = getenv("LOCALAPPDATA");
    if (localApp) {
        snprintf(path, sizeof(path), "%s/Programs/rudy/.agents/skills/%s/SKILL.md", localApp, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
#else
    const char* home = getenv("HOME");
    if (home) {
        snprintf(path, sizeof(path), "%s/.local/share/rudy/.agents/skills/%s/SKILL.md", home, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/.agents/skills/%s/SKILL.md", home, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
#endif

    return NULL;
}

/* openSkillFileForInstall: same as openSkillFile but SKIPS the CWD-relative
   path (#1 above). This avoids the self-overwrite bug where `rudy skills install`
   is run inside a project that already has a (possibly empty/stub) SKILL.md in
   .agents/skills/<name>/SKILL.md — without this guard the install would read
   the empty stub and copy it right back, producing an empty file. */
static FILE* openSkillFileForInstall(const char* skillName) {
    char path[1024];

#ifdef _WIN32
    /* 1. Relative to executable path on Windows (highest priority for install) */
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
        snprintf(path, sizeof(path), "%s/../../.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/../.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
    const char* localApp = getenv("LOCALAPPDATA");
    if (localApp) {
        snprintf(path, sizeof(path), "%s/Programs/rudy/.agents/skills/%s/SKILL.md", localApp, skillName);
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }
    /* 2. One level up (parent project may contain the source skill) */
    snprintf(path, sizeof(path), "../.agents/skills/%s/SKILL.md", skillName);
    {
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }
    /* 3. Two levels up */
    snprintf(path, sizeof(path), "../../.agents/skills/%s/SKILL.md", skillName);
    {
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }
#else
    const char* home = getenv("HOME");
    if (home) {
        FILE* f;
        snprintf(path, sizeof(path), "%s/.local/share/rudy/.agents/skills/%s/SKILL.md", home, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/.agents/skills/%s/SKILL.md", home, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
    /* Parent dirs (but NOT CWD) */
    snprintf(path, sizeof(path), "../.agents/skills/%s/SKILL.md", skillName);
    {
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }
    snprintf(path, sizeof(path), "../../.agents/skills/%s/SKILL.md", skillName);
    {
        FILE* f = fopen(path, "rb");
        if (f) return f;
    }
#endif

    return NULL;
}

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
    fprintf(f, "---\n");
    fprintf(f, "name: %s\n", skill->name);
    fprintf(f, "description: %s\n", skill->summary);
    fprintf(f, "metadata:\n");
    fprintf(f, "  author: RudyCity\n");
    fprintf(f, "  version: \"%s\"\n", RUDY_VERSION);
    fprintf(f, "  alias: %s\n", skill->shortName);
    fprintf(f, "---\n\n");
    fprintf(f, "# %s (`%s`)\n\n", skill->title, skill->name);
    fprintf(f, "## Summary\n%s\n\n", skill->summary);
    fprintf(f, "## When To Use\n%s\n\n", skill->whenToUse);
    fprintf(f, "## Language Reference\n");
    fprintf(f, "For comprehensive language reference, run `rudy skills` or `rudy skill %s`.\n", skill->shortName);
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
    fprintf(f, "\nTo read any skill's complete reference from the terminal:\n");
    fprintf(f, "```bash\n");
    fprintf(f, "rudy skill <alias>      # e.g. rudy skill syntax\n");
    fprintf(f, "rudy skills             # list all available skills\n");
    fprintf(f, "```\n\n");
    fprintf(f, "---\n\n");
    fprintf(f, "## 🚀 Key CLI Commands\n\n");
    fprintf(f, "- **Run script:** `rudy main.rdy`\n");
    fprintf(f, "- **Format code:** `rudy format src/`\n");
    fprintf(f, "- **Build standalone executable:** `rudy build main.rdy -o dist/app.exe`\n");
    fprintf(f, "- **Manage dependencies:** `rudy pkg install <package>`\n");
    fprintf(f, "- **Run tests:** `rudy test tests/`\n");
    fprintf(f, "- **Re-sync skills:** `rudy skills install`\n\n");
    fprintf(f, "---\n\n");
    fprintf(f, "## 🐍 Python Syntax Compatibility Quick Reference\n\n");
    fprintf(f, "- **Default arguments:** `def f(x, eps=1e-6):` (100%% supported)\n");
    fprintf(f, "- **Ternary expressions:** `x if cond else y` (short-circuiting supported)\n");
    fprintf(f, "- **Variadics:** `def f(*args, **kwargs):` (packed to list/dict)\n");
    fprintf(f, "- **Keyword calls:** `f(x=10, y=20)` and call unpacking `f(*list_val, **dict_val)`\n");
    fprintf(f, "- **Comprehensions:** List `[x for x in seq]`, Dict `{k: v for k, v in items}`, Set `{x for x in seq}`\n");
    fprintf(f, "- **Async compound statements:** `async with ctx as c:` and `async for item in stream:`\n");
    fprintf(f, "- **Indentation:** 4 spaces, Python block scoping rules.\n");
    fclose(f);
    return true;
}

int installSkillToProject(const char* skillQuery, const char* targetDir) {
    if (!targetDir || strlen(targetDir) == 0) targetDir = ".";

    const RudySkillInfo* skill = findRudySkill(skillQuery);
    if (!skill) {
        fprintf(stderr, "Error: Unknown skill '%s'. Run 'rudy skills' to see available skills.\n", skillQuery);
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
        fprintf(stderr, "Error: Failed to create directory '%s'.\n", skillDir);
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

    fprintf(stderr, "Error: Failed to write skill '%s' to '%s'.\n", skill->name, dstFile);
    return 1;
}

int installAllSkillsToProject(const char* targetDir) {
    if (!targetDir || strlen(targetDir) == 0) targetDir = ".";

    printf("================================================================================\n");
    printf("                  Installing Rudy AI Skills -> %s/.agents/skills/              \n", targetDir);
    printf("================================================================================\n");

    int installed = 0;
    for (int i = 0; i < SKILL_COUNT; i++) {
        if (installSkillToProject(SKILLS[i].name, targetDir) == 0) {
            installed++;
        }
    }

    bool createdAgents = generateAgentsMd(targetDir);
    if (createdAgents) {
        char agentsPath[1024];
        if (strcmp(targetDir, ".") == 0 || strcmp(targetDir, "./") == 0 || strcmp(targetDir, ".\\") == 0) {
            snprintf(agentsPath, sizeof(agentsPath), "AGENTS.md");
        } else {
            snprintf(agentsPath, sizeof(agentsPath), "%s/AGENTS.md", targetDir);
        }
        printf("\n  [✓] Created AI agent workflow guide -> %s\n", agentsPath);
    }

    printf("\n--------------------------------------------------------------------------------\n");
    printf("Successfully installed %d of %d Rudy AI skills into '%s/.agents/skills/'.\n", installed, SKILL_COUNT, targetDir);
    printf("AI coding assistants (Cursor, Claude, Antigravity, Copilot) will now automatically\n");
    printf("recognize Rudy syntax, stdlib APIs, concurrency models, and project workflows!\n");
    printf("================================================================================\n");

    return (installed == SKILL_COUNT) ? 0 : 1;
}

int printSkillContent(const char* skillQuery) {
    const RudySkillInfo* skill = findRudySkill(skillQuery);
    if (!skill) {
        fprintf(stderr, "Error: Unknown skill '%s'.\n", skillQuery);
        fprintf(stderr, "Run 'rudy skills' to list all %d available skills.\n", SKILL_COUNT);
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
    printf("# Skill: %s\n\n", skill->title);
    printf("**Name:** `%s` (alias: `%s`)\n\n", skill->name, skill->shortName);
    printf("## Summary\n%s\n\n", skill->summary);
    printf("## When To Use\n%s\n\n", skill->whenToUse);
    printf("## Note for AI Agents\n");
    printf("Full unabridged documentation file: `.agents/skills/%s/SKILL.md`\n", skill->name);
    printf("Run `rudy skills` to view all available skills in RudyLang.\n");
    return 0;
}

int handleSkillsCommand(int argc, const char* argv[]) {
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
        if (argc >= 4) {
            const RudySkillInfo* sk = findRudySkill(argv[3]);
            if (sk != NULL || strcmp(argv[3], "all") == 0) {
                targetSkill = argv[3];
                if (argc >= 5) targetPath = argv[4];
            } else {
                targetPath = argv[3];
            }
        }
        if (targetSkill == NULL || strcmp(targetSkill, "all") == 0) {
            return installAllSkillsToProject(targetPath);
        } else {
            return installSkillToProject(targetSkill, targetPath);
        }
    }

    if (strcmp(arg, "read") == 0 || strcmp(arg, "show") == 0 || strcmp(arg, "get") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: rudy skills read <skill-name>\n");
            return 1;
        }
        return printSkillContent(argv[3]);
    }

    /* Direct query e.g. `rudy skills syntax` or `rudy skill rudy-concurrency` */
    return printSkillContent(arg);
}
