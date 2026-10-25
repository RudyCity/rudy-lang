#!/usr/bin/env python3
"""Task 28 / KI-24: make byte literals honest.

- type() reports 'bytes' / 'bytearray' (builtinType).
- len() accepts bytes / bytearray (builtinLen).
- New OBJ_BYTES branch in callObjectMethod: len/length + decode(codec='utf-8',
  strict UTF-8 validation).
- str.encode() returns real bytes (was a no-op stub returning the receiver).
- int.to_bytes() returns real bytes (was a raw ObjString).
- Test #43 rewritten to CPython semantics (b"..." != "...", decode-based
  comparison, type()/len() checks, to_bytes content check).

Run from repo root:  python3 tools/dev/patch_t28_ki24_bytes.py
Idempotent: files already carrying the patch are reported and skipped.
"""
import re
import sys

FILES = {}

# ---------------------------------------------------------------- builtin_core.c
FILES["src/stdlib/builtin_core.c"] = [
    # 1. builtinType: register bytes/bytearray names
    {
        "guard": "case OBJ_BYTES:        typeName = \"bytes\"",
        "pat": r'(case OBJ_TENSOR:\s+typeName = "tensor"; break;\n)',
        "ins": '                case OBJ_BYTES:        typeName = "bytes"; break;\n'
               '                case OBJ_BYTEARRAY:    typeName = "bytearray"; break;\n',
    },
    # 2. builtinLen: accept bytes/bytearray
    {
        "guard": "if (IS_BYTES(val)) return INT_VAL(AS_BYTES(val)->length);",
        "pat": r'(if \(IS_STRING\(val\)\) return INT_VAL\(AS_STRING\(val\)->length\);\n)',
        "ins": '    if (IS_BYTES(val)) return INT_VAL(AS_BYTES(val)->length);\n'
               '    if (IS_BYTEARRAY(val)) return INT_VAL(AS_BYTEARRAY(val)->count);\n',
    },
]

# ---------------------------------------------------------------- builtin_methods.c
UTF8_HELPER = (
    "/* KI-24: strict UTF-8 validation for bytes.decode(). */\n"
    "static bool utf8BytesValid(const uint8_t* s, int len) {\n"
    "    int i = 0;\n"
    "    while (i < len) {\n"
    "        uint8_t c = s[i];\n"
    "        if (c < 0x80) { i++; continue; }\n"
    "        if ((c & 0xE0) == 0xC0) {\n"
    "            if (c < 0xC2 || i + 1 >= len || (s[i + 1] & 0xC0) != 0x80) return false;\n"
    "            i += 2;\n"
    "        } else if ((c & 0xF0) == 0xE0) {\n"
    "            if (i + 2 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80) return false;\n"
    "            if ((c == 0xE0 && s[i + 1] < 0xA0) || (c == 0xED && s[i + 1] > 0x9F)) return false;\n"
    "            i += 3;\n"
    "        } else if ((c & 0xF8) == 0xF0) {\n"
    "            if (i + 3 >= len || (s[i + 1] & 0xC0) != 0x80 || (s[i + 2] & 0xC0) != 0x80 || (s[i + 3] & 0xC0) != 0x80) return false;\n"
    "            if (c > 0xF4 || (c == 0xF0 && s[i + 1] < 0x90) || (c == 0xF4 && s[i + 1] > 0x8F)) return false;\n"
    "            i += 4;\n"
    "        } else {\n"
    "            return false;\n"
    "        }\n"
    "    }\n"
    "    return true;\n"
    "}\n"
)

BYTES_BRANCH = (
    "    if (IS_BYTES(receiver)) {\n"
    "        ObjBytes* bytes = AS_BYTES(receiver);\n"
    "        if (strcmp(methodName, \"len\") == 0 || strcmp(methodName, \"length\") == 0) {\n"
    "            *outResult = INT_VAL(bytes->length);\n"
    "            return true;\n"
    "        }\n"
    "        if (strcmp(methodName, \"decode\") == 0) {\n"
    "            const char* codec = \"utf-8\";\n"
    "            if (argCount >= 1) {\n"
    "                if (!IS_STRING(args[0])) {\n"
    "                    runtimeError(\"bytes.decode() codec must be a string.\");\n"
    "                    return false;\n"
    "                }\n"
    "                codec = AS_CSTRING(args[0]);\n"
    "            }\n"
    "            if (strcmp(codec, \"utf-8\") != 0 && strcmp(codec, \"utf8\") != 0) {\n"
    "                runtimeError(\"bytes.decode() unsupported codec '%s' (only 'utf-8').\", codec);\n"
    "                return false;\n"
    "            }\n"
    "            if (bytes->length > 0 && !utf8BytesValid(bytes->bytes, bytes->length)) {\n"
    "                runtimeError(\"bytes.decode(): invalid utf-8 byte sequence.\");\n"
    "                return false;\n"
    "            }\n"
    "            *outResult = OBJ_VAL(copyString((const char*)bytes->bytes, bytes->length));\n"
    "            return true;\n"
    "        }\n"
    "        return false;\n"
    "    }\n"
)

TO_BYTES_OLD = re.compile(
    r'char\* buf = \(char\*\)malloc\(length > 0 \? \(size_t\)length : 1\);[\s\S]*?'
    r'\*outResult = OBJ_VAL\(takeString\(buf, length\)\);'
)
TO_BYTES_NEW = (
    "uint8_t stackBuf[1024];\n"
    "            uint64_t uval = (uint64_t)val;\n"
    "            for (int i = 0; i < length; i++) {\n"
    "                int byteIdx = isLittle ? i : (length - 1 - i);\n"
    "                stackBuf[byteIdx] = (uint8_t)((uval >> (i * 8)) & 0xFF);\n"
    "            }\n"
    "            *outResult = OBJ_VAL(allocateBytes(stackBuf, length));"
)

FILES["src/stdlib/builtin_methods.c"] = [
    # 1. UTF-8 helper after the include
    {
        "guard": "utf8BytesValid",
        "pat": r'(#include "rudy/stdlib/builtin_internal\.h"\n)',
        "ins": "\n" + UTF8_HELPER,
    },
    # 2. OBJ_BYTES method branch before the dict dispatcher line
    {
        "guard": 'if (IS_BYTES(receiver)) {\n        ObjBytes* bytes = AS_BYTES(receiver);',
        "pat": r'(    if \(IS_DICT\(receiver\)\) return callDictMethod)',
        "ins": BYTES_BRANCH,
        "mode": "before",
    },
    # 3. to_bytes returns real bytes
    {
        "guard": "OBJ_VAL(allocateBytes(stackBuf, length));",
        "pat": None,  # block replace, see TO_BYTES_OLD
        "block": (TO_BYTES_OLD, TO_BYTES_NEW),
    },
]

# ---------------------------------------------------------------- builtin_methods_str.c
ENCODE_OLD = re.compile(
    r'if \(strcmp\(methodName, "encode"\) == 0 \|\| strcmp\(methodName, "decode"\) == 0\) \{\s*'
    r'\*outResult = receiver;\s*return true;\s*\}'
)
ENCODE_NEW = (
    "if (strcmp(methodName, \"encode\") == 0) {\n"
    "            const char* codec = \"utf-8\";\n"
    "            if (argCount >= 1) {\n"
    "                if (!IS_STRING(args[0])) {\n"
    "                    runtimeError(\"str.encode() codec must be a string.\");\n"
    "                    return false;\n"
    "                }\n"
    "                codec = AS_CSTRING(args[0]);\n"
    "            }\n"
    "            if (strcmp(codec, \"utf-8\") != 0 && strcmp(codec, \"utf8\") != 0) {\n"
    "                runtimeError(\"str.encode() unsupported codec '%s' (only 'utf-8').\", codec);\n"
    "                return false;\n"
    "            }\n"
    "            *outResult = OBJ_VAL(allocateBytes((const uint8_t*)str->chars, str->length));\n"
    "            return true;\n"
    "        }\n"
    "        /* KI-24 note: str.decode() stays a compatibility no-op returning the\n"
    "           receiver (pre-existing behavior); real decoding lives on bytes. */\n"
    "        if (strcmp(methodName, \"decode\") == 0) {\n"
    "            *outResult = receiver;\n"
    "            return true;\n"
    "        }"
)

FILES["src/stdlib/builtin_methods_str.c"] = [
    {
        "guard": 'str.encode() codec must be a string',
        "pat": None,
        "block": (ENCODE_OLD, ENCODE_NEW),
    },
]

# ---------------------------------------------------------------- test_suite_syntax_ext.c
NEW_TEST = r'''        "# 43. Byte string literals: CPython semantics (bytes are not str)\n"
        "b1 = b\"hello world\"\n"
        "b2 = b'\\x41\\x42\\x43'\n"
        "if type(b1) != 'bytes':\n"
        "    raise 'FAIL: bytes type name'\n"
        "if b1 == 'hello world':\n"
        "    raise 'FAIL: bytes must not equal str'\n"
        "if b1 != b\"hello world\":\n"
        "    raise 'FAIL: b1 byte literal equality'\n"
        "if b2 != b\"ABC\":\n"
        "    raise 'FAIL: b2 hex escapes'\n"
        "if len(b1) != 11:\n"
        "    raise 'FAIL: len(bytes)'\n"
        "if b1.decode() != 'hello world':\n"
        "    raise 'FAIL: bytes.decode() default utf-8'\n"
        "if b2.decode('utf-8') != 'ABC':\n"
        "    raise 'FAIL: bytes.decode(utf-8)'\n"
        "num = 42\n"
        "nb = num.to_bytes(4, 'little')\n"
        "if type(nb) != 'bytes':\n"
        "    raise 'FAIL: to_bytes returns bytes'\n"
        "if len(nb) != 4:\n"
        "    raise 'FAIL: num.to_bytes length'\n"
        "num2 = 16961\n"
        "nb2 = num2.to_bytes(2, 'little')\n"
        "if nb2 != b\"AB\":\n"
        "    raise 'FAIL: to_bytes little-endian content'\n"
        "if num.bit_length() != 6:\n"
        "    raise 'FAIL: num.bit_length'\n"
        "s_enc = 'test'.encode('utf-8')\n"
        "if type(s_enc) != 'bytes':\n"
        "    raise 'FAIL: str.encode returns bytes'\n"
        "if s_enc != b\"test\":\n"
        "    raise 'FAIL: str.encode utf-8 bytes'\n"
        "if s_enc.decode('utf-8') != 'test':\n"
        "    raise 'FAIL: encode/decode roundtrip'\n";'''


def patch_test(path):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = raw.count("\r\n") > (raw.count("\n") / 2)
    t = raw.replace("\r\n", "\n") if crlf else raw
    if "FAIL: bytes type name" in t:
        print("PATCHED-ALREADY tests/test_suite_syntax_ext.c")
        return True
    try:
        start = t.index('"# 43. Byte string literals')
        e = t.index("raise 'FAIL: encode/decode'", start)
        semi = t.index('";', e) + 2
    except ValueError:
        print("ANCHOR_FAIL tests/test_suite_syntax_ext.c section #43")
        return False
    t = t[:start] + NEW_TEST + t[semi:]
    if crlf:
        t = t.replace("\n", "\r\n")
    open(path, "wb").write(t.encode("utf-8"))
    print("PATCHED tests/test_suite_syntax_ext.c")
    return True


def patch_file(path, edits):
    raw = open(path, "rb").read().decode("utf-8")
    crlf = raw.count("\r\n") > (raw.count("\n") / 2)
    t = raw.replace("\r\n", "\n") if crlf else raw
    already = all(guard in t for guard, _ in ((e["guard"], 0) for e in edits))
    if already:
        print("PATCHED-ALREADY " + path)
        return True
    for e in edits:
        if e["guard"] in t:
            print("GUARD_FAIL %s: %s present but other edits pending" % (path, e["guard"][:40]))
            return False
        if "block" in e:
            rx, new = e["block"]
            if len(rx.findall(t)) != 1:
                print("BLOCK_FAIL %s: matches=%d" % (path, len(rx.findall(t))))
                return False
            t = rx.sub(lambda m: new, t, count=1)
        else:
            rx = re.compile(e["pat"])
            if len(rx.findall(t)) != 1:
                print("ANCHOR_FAIL %s: matches=%d" % (path, len(rx.findall(t))))
                return False
            ins = e["ins"]
            if e.get("mode") == "before":
                t = rx.sub(lambda m: ins + m.group(0), t, count=1)
            else:
                t = rx.sub(lambda m: m.group(0) + ins, t, count=1)
    if crlf:
        t = t.replace("\n", "\r\n")
    open(path, "wb").write(t.encode("utf-8"))
    print("PATCHED " + path)
    return True


def main():
    ok = True
    for path, edits in FILES.items():
        ok = patch_file(path, edits) and ok
    ok = patch_test("tests/test_suite_syntax_ext.c") and ok
    if not ok:
        sys.exit(1)
    print("ALL_PATCHES_OK")


main()
