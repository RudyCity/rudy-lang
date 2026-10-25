"""P3-1 wiring: connect the trace JIT (src/runtime/jit.c) to the VM, CLI,
object teardown and the test suite. The jit.c/jit.h rewrite and the new
tests/test_suite_trace_jit.c are transferred by file-write, not by this
script. Idempotent: re-running skips already-applied hunks.
"""
import io
import sys

REPO = r"G:\project\rudy-lang"


def rd(path):
    with io.open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def wr(path, s):
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(s)


def patch(path, edits, label):
    """edits: list of (old, new). Fails loudly on a missing anchor."""
    s = rd(path)
    orig = s
    for i, (old, new) in enumerate(edits):
        if new in s:
            print(f"[skip] {label} hunk {i} already applied")
            continue
        if old not in s:
            print(f"[FATAL] {label} hunk {i}: anchor not found:")
            print(old[:200])
            sys.exit(1)
        s = s.replace(old, new, 1)
    if s != orig:
        wr(path, s)
        print(f"[ok] {label} patched")
    else:
        print(f"[ok] {label} nothing to do")


# 1) src/runtime/vm.c — include, dispatch-loop record hook, back-edge hooks
patch(
    REPO + r"\src\runtime\vm.c",
    [
        (
            '#include "rudy/core/exceptions.h"\n',
            '#include "rudy/core/exceptions.h"\n#include "rudy/runtime/jit.h"\n',
        ),
        (
            '        if (UNLIKELY(vm.stackTop >= vm.stack + STACK_MAX - 4)) {\n'
            '            RUNTIME_ERROR("Stack overflow: Maximum stack depth exceeded (%d).", STACK_MAX);\n'
            '        }\n'
            '        uint8_t instruction = READ_BYTE();',
            '        if (UNLIKELY(vm.stackTop >= vm.stack + STACK_MAX - 4)) {\n'
            '            RUNTIME_ERROR("Stack overflow: Maximum stack depth exceeded (%d).", STACK_MAX);\n'
            '        }\n'
            '        if (UNLIKELY(g_jitRecorderState != 0)) jitRecordHook(frame);\n'
            '        uint8_t instruction = READ_BYTE();',
        ),
        (
            '            case OP_LOOP: {\n'
            '                uint16_t offset = READ_SHORT();\n'
            '                frame->ip -= offset;\n'
            '                break;\n'
            '            }',
            '            case OP_LOOP: {\n'
            '                uint16_t offset = READ_SHORT();\n'
            '                /* P3-1: hot-loop counter / trace execution. */\n'
            '                if (UNLIKELY(g_jitEnabled) && jitBackEdgeHook(frame, frame->ip - offset)) break;\n'
            '                frame->ip -= offset;\n'
            '                break;\n'
            '            }',
        ),
        (
            '            case OP_INCR_LOOP: {\n'
            '                uint8_t varSlot = READ_BYTE();\n'
            '                uint8_t stopSlot = READ_BYTE();\n'
            '                uint16_t offset = READ_SHORT();\n'
            '                if (++frame->slots[varSlot].as.integer < frame->slots[stopSlot].as.integer) {\n'
            '                    frame->ip -= offset;\n'
            '                }\n'
            '                break;\n'
            '            }',
            '            case OP_INCR_LOOP: {\n'
            '                uint8_t varSlot = READ_BYTE();\n'
            '                uint8_t stopSlot = READ_BYTE();\n'
            '                uint16_t offset = READ_SHORT();\n'
            '                /* P3-1: hot-loop counter / trace execution. */\n'
            '                if (UNLIKELY(g_jitEnabled) && jitBackEdgeHook(frame, frame->ip - offset)) break;\n'
            '                if (++frame->slots[varSlot].as.integer < frame->slots[stopSlot].as.integer) {\n'
            '                    frame->ip -= offset;\n'
            '                }\n'
            '                break;\n'
            '            }',
        ),
    ],
    "vm.c",
)

# 2) src/tooling/cli.c — --no-jit long option + honest help text
patch(
    REPO + r"\src\tooling\cli.c",
    [
        (
            '            if (strcmp(arg, "--version") == 0) { opts->printVersion = true; return 1; }',
            '            if (strcmp(arg, "--version") == 0) { opts->printVersion = true; return 1; }\n'
            '            if (strcmp(arg, "--no-jit") == 0) { opts->xNoJit = true; i++; continue; }',
        ),
        (
            '"  -X no-jit           : Disable Tier-2 JIT compilation\\n"',
            '"  -X no-jit / --no-jit : Disable the JIT (trace tier + binary synthesis)\\n"',
        ),
    ],
    "cli.c",
)

# 3) src/tooling/main.c — apply the kill-switch right after option parsing
patch(
    REPO + r"\src\tooling\main.c",
    [
        (
            '#include "rudy/runtime/hot_reload.h"\n',
            '#include "rudy/runtime/hot_reload.h"\n#include "rudy/runtime/jit.h"\n',
        ),
        (
            '    int parseRes = parseCliOptions(argc, argv, &opts);\n'
            '    if (parseRes < 0) {\n'
            '        freeVM();\n'
            '        return 2;\n'
            '    }',
            '    int parseRes = parseCliOptions(argc, argv, &opts);\n'
            '    if (parseRes < 0) {\n'
            '        freeVM();\n'
            '        return 2;\n'
            '    }\n'
            '    /* P3-1: -X no-jit / --no-jit disables the trace JIT before any code runs. */\n'
            '    if (opts.xNoJit) jitSetEnabled(false);',
        ),
    ],
    "main.c",
)

# 4) src/core/memory.c — freeObject(OBJ_FUNCTION) drops that function's traces
mem = REPO + r"\src\core\memory.c"
memEdits = []
memSrc = rd(mem)
if '#include "rudy/runtime/jit.h"' not in memSrc:
    anchor = '#include "rudy/core/memory.h"\n'
    if anchor not in memSrc:
        print("[FATAL] memory.c include anchor not found")
        sys.exit(1)
    memEdits.append((anchor, anchor + '#include "rudy/runtime/jit.h"\n'))
memEdits.append(
    (
        '        case OBJ_FUNCTION: {\n'
        '            ObjFunction* function = (ObjFunction*)object;\n'
        '            freeChunk(&function->chunk);',
        '        case OBJ_FUNCTION: {\n'
        '            ObjFunction* function = (ObjFunction*)object;\n'
        '            jitInvalidateFunction(function); /* P3-1: drop traces for this function */\n'
        '            freeChunk(&function->chunk);',
    )
)
patch(mem, memEdits, "memory.c")

# 5) tests/test_runner.c — register the new suite
patch(
    REPO + r"\tests\test_runner.c",
    [
        (
            '    {"testSyntaxFundamentalsAndStdlibExtSuite", testSyntaxFundamentalsAndStdlibExtSuite},',
            '    {"testSyntaxFundamentalsAndStdlibExtSuite", testSyntaxFundamentalsAndStdlibExtSuite},\n'
            '    {"testTraceJitSuite", testTraceJitSuite},',
        )
    ],
    "test_runner.c",
)

# 6) tests/test_suites.h — declare it next to the related suites
patch(
    REPO + r"\tests\test_suites.h",
    [
        (
            "void testSyntaxFundamentalsAndStdlibExtSuite(void);",
            "void testSyntaxFundamentalsAndStdlibExtSuite(void);\nvoid testTraceJitSuite(void);",
        )
    ],
    "test_suites.h",
)

print("P3-1 wiring complete.")
