#include "rudy/skills_cli.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
#include <windows.h>
#endif

static const RudySkillInfo SKILLS[] = {
    {
        "rudy-syntax-fundamentals",
        "syntax",
        "Rudy Syntax Fundamentals",
        "Core syntax, types (int, float, str, bool, list, dict, set, tuple), control flow, "
        "functions, OOP classes/methods, comprehensions, match/case, lambdas, decorators, "
        "with-statements, multi-assignment, and nonlocal scoping.",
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
        "Complete module APIs for math, json, os, sys, time, random, hashlib, sqlite3, re (regex), "
        "base64, csv, socket, http, plus global built-in functions (len, range, print, str, int, etc.).",
        "When looking up standard library APIs, file I/O operations, cryptographic functions, "
        "database persistence, or regular expressions."
    },
    {
        "rudy-tooling",
        "tooling",
        "Rudy CLI Tooling & Workflows",
        "Unified CLI commands: run, build (standalone .exe), transpile (to C11/WASM), format, "
        "pkg (PubGrub package manager), dev (live reload), test runner, rdb step debugger, and REPL.",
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

    /* 2. Short name match (e.g. 'syntax', 'stdlib', 'edge') */
    for (int i = 0; i < SKILL_COUNT; i++) {
        if (strEqualsIgnoreCase(SKILLS[i].shortName, query)) return &SKILLS[i];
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
        printf("  [%d] %-26s (alias: %s)\n", i + 1, s->name, s->shortName);
        printf("      Title   : %s\n", s->title);
        printf("      Summary : %s\n", s->summary);
        printf("      When    : %s\n\n", s->whenToUse);
    }

    printf("--------------------------------------------------------------------------------\n");
    printf("Usage Examples:\n");
    printf("  rudy skills                       : Display this skills list\n");
    printf("  rudy skill syntax                 : Read full Rudy syntax reference\n");
    printf("  rudy skill concurrency            : Read coroutines, actors, and threads guide\n");
    printf("  rudy skill stdlib                 : Read complete standard library APIs\n");
    printf("  rudy skill tooling                : Read CLI commands, build & transpile docs\n");
    printf("  rudy --skill rudy-edge            : Read Cloudflare & serverless edge guide\n");
    printf("================================================================================\n");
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
        snprintf(path, sizeof(path), "%s/../../.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
        snprintf(path, sizeof(path), "%s/../.agents/skills/%s/SKILL.md", exePath, skillName);
        f = fopen(path, "rb");
        if (f) return f;
    }
#endif

    return NULL;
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
    if (strcmp(arg, "list") == 0 || strcmp(arg, "--list") == 0 || strcmp(arg, "-l") == 0) {
        printSkillsList();
        return 0;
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
