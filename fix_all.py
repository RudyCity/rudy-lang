with open('src/core/memory.c', 'r') as f:
    mem = f.read()

mem = mem.replace('        case OBJ_BYTEARRAY:\n        case OBJ_COMPLEX: {\n            ObjByteArray* ba = (ObjByteArray*)object;', '        case OBJ_BYTEARRAY: {\n            ObjByteArray* ba = (ObjByteArray*)object;')

with open('src/core/memory.c', 'w') as f:
    f.write(mem)

with open('src/frontend/compiler_expr.c', 'r') as f:
    comp = f.read()

import re

bytes_literal = """void bytesLiteral(bool canAssign) {
    (void)canAssign;
    const char* raw = parser.previous.start;
    int rawLen = parser.previous.length;

    bool isRaw = false;
    int offset = 0;
    if (rawLen >= 3 && ((raw[0] == 'r' || raw[0] == 'R') && (raw[1] == 'b' || raw[1] == 'B'))) {
        isRaw = true;
        offset = 2;
    } else if (rawLen >= 3 && ((raw[0] == 'b' || raw[0] == 'B') && (raw[1] == 'r' || raw[1] == 'R'))) {
        isRaw = true;
        offset = 2;
    } else if (rawLen >= 2 && (raw[0] == 'b' || raw[0] == 'B')) {
        isRaw = false;
        offset = 1;
    }
    raw += offset;
    rawLen -= offset;

    int quoteLen = 1;
    if (rawLen >= 6 && (raw[0] == raw[1] && raw[1] == raw[2])) {
        quoteLen = 3;
    }

    const char* content = raw + quoteLen;
    int contentLen = rawLen - 2 * quoteLen;

    uint8_t* buffer = ALLOCATE(uint8_t, contentLen);
    int outLen = 0;

    for (int i = 0; i < contentLen; i++) {
        if (!isRaw && content[i] == '\\\\' && i + 1 < contentLen) {
            i++;
            switch (content[i]) {
                case 'n': buffer[outLen++] = '\\n'; break;
                case 't': buffer[outLen++] = '\\t'; break;
                case 'r': buffer[outLen++] = '\\r'; break;
                case '\\\\': buffer[outLen++] = '\\\\'; break;
                case '\\'': buffer[outLen++] = '\\''; break;
                case '"': buffer[outLen++] = '"'; break;
                case '0': buffer[outLen++] = '\\0'; break;
                case 'a': buffer[outLen++] = '\\a'; break;
                case 'b': buffer[outLen++] = '\\b'; break;
                case 'f': buffer[outLen++] = '\\f'; break;
                case 'v': buffer[outLen++] = '\\v'; break;
                case 'x': {
                    if (i + 2 < contentLen) {
                        char h1 = content[i + 1];
                        char h2 = content[i + 2];
                        int v1 = (h1 >= '0' && h1 <= '9') ? (h1 - '0') : ((h1 >= 'a' && h1 <= 'f') ? (h1 - 'a' + 10) : ((h1 >= 'A' && h1 <= 'F') ? (h1 - 'A' + 10) : -1));
                        int v2 = (h2 >= '0' && h2 <= '9') ? (h2 - '0') : ((h2 >= 'a' && h2 <= 'f') ? (h2 - 'a' + 10) : ((h2 >= 'A' && h2 <= 'F') ? (h2 - 'A' + 10) : -1));
                        if (v1 >= 0 && v2 >= 0) {
                            buffer[outLen++] = (uint8_t)((v1 << 4) | v2);
                            i += 2;
                            break;
                        }
                    }
                    buffer[outLen++] = '\\\\';
                    buffer[outLen++] = 'x';
                    break;
                }
                default:
                    buffer[outLen++] = '\\\\';
                    buffer[outLen++] = content[i];
                    break;
            }
        } else {
            buffer[outLen++] = content[i];
        }
    }

    ObjBytes* bytesObj = allocateBytes(buffer, outLen);
    FREE_ARRAY(uint8_t, buffer, contentLen);
    emitConstant(OBJ_VAL(bytesObj));
}"""

comp = re.sub(r"void bytesLiteral\(bool canAssign\) \{.*emitConstant\(OBJ_VAL\(bytesObj\)\);\n\}", bytes_literal, comp, flags=re.DOTALL)

with open('src/frontend/compiler_expr.c', 'w') as f:
    f.write(comp)
