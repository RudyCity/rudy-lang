#!/usr/bin/env python3
"""Task 29 (P2-11): KI-4 tensor str()==print() + KI-5 tempfile hygiene.

CRLF-aware, idempotent (safe to re-run; every edit detects ALREADY).
Run from repo root:  python tools/dev/patch_t29_ki4_ki5.py
"""
import re
import sys

FAILURES = []


def load(path):
    with open(path, "rb") as f:
        return f.read().decode("utf-8")


def save(path, text):
    with open(path, "wb") as f:
        f.write(text.encode("utf-8"))


def nl_of(text):
    return "\r\n" if "\r\n" in text else "\n"


def crlf_pattern(anchor):
    """regex for a multi-line anchor, tolerant of CRLF line endings"""
    return r"\r?\n".join(re.escape(p) for p in anchor.split("\n"))


def sub_edit(name, path, anchor, repl_lines, already_marker):
    try:
        s = load(path)
        if already_marker in s:
            print(f"  {name}: ALREADY")
            return
        nl = nl_of(s)
        repl = nl.join(repl_lines)
        pat = crlf_pattern(anchor)
        # callable replacement -> re.subn inserts it literally (no escape processing)
        new, n = re.subn(pat, lambda m: repl, s)
        if n != 1:
            raise AssertionError(f"matched {n} times (expected 1)")
        save(path, new)
        print(f"  {name}: OK")
    except Exception as e:
        FAILURES.append(f"{name}: {e}")
        print(f"  {name}: FAIL {e}")


def span_edit(name, path, start_marker, end_marker, new_middle_lines,
              already_marker, keep_end=True, trailing_blank=2):
    """Replace text between start_marker and end_marker (markers excluded)."""
    try:
        s = load(path)
        if already_marker in s:
            print(f"  {name}: ALREADY")
            return
        nl = nl_of(s)
        si = s.find(start_marker)
        if si < 0:
            raise AssertionError("start marker not found")
        ei = s.find(end_marker, si + len(start_marker))
        if ei < 0:
            raise AssertionError("end marker not found")
        middle = nl.join(new_middle_lines) + nl * trailing_blank
        new = s[:si] + middle + (s[ei:] if keep_end else s[ei + len(end_marker):])
        save(path, new)
        print(f"  {name}: OK")
    except Exception as e:
        FAILURES.append(f"{name}: {e}")
        print(f"  {name}: FAIL {e}")


# ---------------------------------------------------------------- E1: header
E1_ANCHOR = """    char* path;
    char* mode;
    char* encoding;
} ObjFile;"""
E1_REPL = """    char* path;
    char* mode;
    char* encoding;
    bool deleteOnClose; /* KI-5: tempfile.NamedTemporaryFile removes on close */
} ObjFile;"""

# ---------------------------------------------------------- E2: newFile ctor
E2_ANCHOR = """    file->encoding = _strdup("utf-8");
    return file;
}"""
E2_REPL = """    file->encoding = _strdup("utf-8");
    file->deleteOnClose = false; /* KI-5: opt-in via tempfile.NamedTemporaryFile */
    return file;
}"""

# ------------------------------------------- E3: tempfileNamedFileNative body
E3_NEW = [
    "static Value tempfileGetTempDirNative(int argCount, Value* args); /* KI-5 fwd */",
    "",
    "static Value tempfileNamedFileNative(int argCount, Value* args) {",
    "    (void)argCount; (void)args;",
    "    /* KI-5 (P2-11): Python's NamedTemporaryFile(delete=True, dir=gettempdir())",
    "       must not leak rudy_tmp_*.tmp into the current working directory. The",
    "       file now lives in the system temp dir and is removed on close (the",
    "       ObjFile carries deleteOnClose; honored by close(), __exit__() and the",
    "       GC free path in memory.c). */",
    "    static unsigned seq = 0;",
    "#ifdef _WIN32",
    "    const char* sep = \"\\\\\";",
    "#define T29_KI5_GETPID _getpid",
    "#else",
    "    const char* sep = \"/\";",
    "#define T29_KI5_GETPID getpid",
    "#endif",
    "    Value dirVal = tempfileGetTempDirNative(0, NULL);",
    "    if (!IS_STRING(dirVal)) return NONE_VAL;",
    "    const char* dir = AS_CSTRING(dirVal);",
    "    char path[1024];",
    "    FILE* f = NULL;",
    "    for (int attempt = 0; attempt < 64 && f == NULL; attempt++) {",
    "        snprintf(path, sizeof(path), \"%s%srudy_tmp_%ld_%u_%u.tmp\",",
    "                 dir, sep, (long)clock(), (unsigned)T29_KI5_GETPID(), seq++);",
    "        f = fopen(path, \"w+\");",
    "    }",
    "    if (f == NULL) return NONE_VAL;",
    "    ObjFile* fileObj = newFile(f, path, \"w+\");",
    "    fileObj->deleteOnClose = true;",
    "    return OBJ_VAL(fileObj);",
    "}",
]
E3_START = "static Value tempfileNamedFileNative(int argCount, Value* args) {"
E3_END = "static Value tempfileGetTempDirNative(int argCount, Value* args) {"

# --------------------------------------------------- E4a/E4b: close/__exit__
E4A_ANCHOR = """        if (strcmp(methodName, "close") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            *outResult = NONE_VAL;
            return true;
        }"""
E4A_REPL = """        if (strcmp(methodName, "close") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            if (file->deleteOnClose && file->path != NULL) {
                remove(file->path); /* KI-5: delete=True */
                file->deleteOnClose = false;
            }
            *outResult = NONE_VAL;
            return true;
        }"""
E4B_ANCHOR = """        if (strcmp(methodName, "__exit__") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            *outResult = NONE_VAL;
            return true;
        }"""
E4B_REPL = """        if (strcmp(methodName, "__exit__") == 0) {
            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->handle = NULL;
                file->isOpen = false;
            }
            if (file->deleteOnClose && file->path != NULL) {
                remove(file->path); /* KI-5: delete=True */
                file->deleteOnClose = false;
            }
            *outResult = NONE_VAL;
            return true;
        }"""

# ------------------------------------------------------- E5: GC free path
E5_ANCHOR = """            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->isOpen = false;
            }
            if (file->path) free(file->path);"""
E5_REPL = """            if (file->isOpen && file->handle != NULL) {
                fclose(file->handle);
                file->isOpen = false;
            }
            if (file->deleteOnClose && file->path != NULL) {
                remove(file->path); /* KI-5: NamedTemporaryFile delete=True */
                file->deleteOnClose = false;
            }
            if (file->path) free(file->path);"""

# -------------------------------------------- E6: tensor renderer helper
HELPER = """/* KI-4 (P2-11): single tensor renderer shared by print and str().
   Byte-identical to the historical printObject tensor output so benchmark
   tokens and regression expectations are unchanged. */
static char* tensorToStringAlloc(ObjTensor* t) {
    size_t cap = 256, len = 0;
    char* buf = (char*)malloc(cap);
    if (buf == NULL) return NULL;
#define T29_APP(...) do { \\
        char t29tmp[160]; \\
        int t29n = snprintf(t29tmp, sizeof(t29tmp), __VA_ARGS__); \\
        if (t29n > 0) { \\
            if (len + (size_t)t29n + 1 > cap) { \\
                size_t t29cap2 = cap; \\
                while (len + (size_t)t29n + 1 > t29cap2) t29cap2 *= 2; \\
                char* t29nb = (char*)realloc(buf, t29cap2); \\
                if (t29nb == NULL) { free(buf); return NULL; } \\
                buf = t29nb; cap = t29cap2; \\
            } \\
            memcpy(buf + len, t29tmp, (size_t)t29n); \\
            len += (size_t)t29n; \\
        } \\
    } while (0)
    const double* tData = t->data ? t->data : tensorGetDataOrDequant(t);
    if (!tData) {
        T29_APP("<quantized_tensor %lld elements, flags=0x%x>",
                (long long)t->totalElements, (unsigned int)t->intParam1);
    } else if (t->ndim == 1) {
        T29_APP("tensor([");
        for (int64_t i = 0; i < t->shape[0]; i++) {
            T29_APP("%.4g", tData[i]);
            if (i < t->shape[0] - 1) T29_APP(", ");
        }
        T29_APP("])");
    } else if (t->ndim == 2) {
        T29_APP("tensor([\\n");
        for (int64_t r = 0; r < t->shape[0]; r++) {
            T29_APP("  [");
            for (int64_t c = 0; c < t->shape[1]; c++) {
                T29_APP("%.4g", tData[r * t->shape[1] + c]);
                if (c < t->shape[1] - 1) T29_APP(", ");
            }
            T29_APP("]");
            if (r < t->shape[0] - 1) T29_APP(",\\n");
        }
        T29_APP("\\n])");
    } else {
        T29_APP("<tensor %lld elements, shape (", (long long)t->totalElements);
        for (int i = 0; i < t->ndim; i++) {
            T29_APP("%lld", (long long)t->shape[i]);
            if (i < t->ndim - 1) T29_APP(", ");
        }
        T29_APP(")>");
    }
    buf[len] = '\\0';
#undef T29_APP
    return buf;
}

void printObject(Value value) {"""

# ------------------------------------------- E7: printObject tensor case
E7_START = "        case OBJ_TENSOR: {"
E7_END = "        case OBJ_GENERATOR: {"
E7_NEW = [
    "        case OBJ_TENSOR: {",
    "            /* KI-4 (P2-11): print and str() share one renderer; the exact",
    "               historical printObject format is preserved byte-for-byte. */",
    "            char* ts = tensorToStringAlloc(AS_TENSOR(value));",
    "            if (ts != NULL) {",
    "                fputs(ts, stdout);",
    "                free(ts);",
    "            }",
    "            break;",
    "        }",
]

# ------------------------------------------ E8: valueToStringAlloc case
E8_ANCHOR = """        case OBJ_TENSOR: {
            ObjTensor* t = AS_TENSOR(value);
            char* buffer = (char*)malloc(128);
            sprintf(buffer, "<tensor %lld elements>", (long long)t->totalElements);
            return buffer;
        }"""
E8_REPL = """        case OBJ_TENSOR: {
            /* KI-4 (P2-11): str() must agree with print() - same renderer. */
            return tensorToStringAlloc(AS_TENSOR(value));
        }"""


def main():
    print("== Task 29 patch: KI-4 + KI-5 (P2-11) ==")

    print("[1/6] include/rudy/core/object.h")
    sub_edit("E1-objfile-deleteOnClose", "include/rudy/core/object.h",
             E1_ANCHOR, E1_REPL.split("\n"), "deleteOnClose")

    print("[2/6] src/core/object_core.c")
    sub_edit("E2-newFile-init-flag", "src/core/object_core.c",
             E2_ANCHOR, E2_REPL.split("\n"), "deleteOnClose = false")

    print("[3/6] src/stdlib/builtin_stdlib_io.c")
    span_edit("E3-tempfileNamedFileNative", "src/stdlib/builtin_stdlib_io.c",
              E3_START, E3_END, E3_NEW, "KI-5 (P2-11)")

    print("[4/6] src/stdlib/builtin_methods_io_db.c")
    sub_edit("E4a-close-delete", "src/stdlib/builtin_methods_io_db.c",
             E4A_ANCHOR, E4A_REPL.replace("KI-5: delete=True",
                                          "KI-5: close deletes").split("\n"),
             "KI-5: close deletes")
    sub_edit("E4b-exit-delete", "src/stdlib/builtin_methods_io_db.c",
             E4B_ANCHOR, E4B_REPL.replace("KI-5: delete=True",
                                          "KI-5: __exit__ deletes").split("\n"),
             "KI-5: __exit__ deletes")

    print("[5/6] src/core/memory.c")
    sub_edit("E5-free-delete", "src/core/memory.c",
             E5_ANCHOR, E5_REPL.split("\n"), "KI-5: NamedTemporaryFile delete=True")

    print("[6/6] src/core/object_print.c")
    sub_edit("E6-helper-insert", "src/core/object_print.c",
             "void printObject(Value value) {", HELPER.split("\n"),
             "single tensor renderer shared by print and str")
    span_edit("E7-print-tensor-case", "src/core/object_print.c",
              E7_START, E7_END, E7_NEW, "print and str() share one renderer",
              trailing_blank=1)
    sub_edit("E8-str-tensor-case", "src/core/object_print.c",
             E8_ANCHOR, E8_REPL.split("\n"), "str() must agree with print()")

    print("== done ==")
    if FAILURES:
        print("FAILURES:")
        for f in FAILURES:
            print("  -", f)
        sys.exit(1)
    print("ALL-OK")


if __name__ == "__main__":
    main()
