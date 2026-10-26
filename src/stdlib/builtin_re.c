#include "rudy/stdlib/builtin_internal.h"
#include <ctype.h>

// =============================================================================
// Full-Featured Regex Engine & re Module for Rudy
// =============================================================================

#define MAX_RE_INSTS 1024
#define MAX_RE_GROUPS 32

typedef enum {
    INST_CHAR,
    INST_DOT,
    INST_DIGIT,
    INST_NOT_DIGIT,
    INST_WORD,
    INST_NOT_WORD,
    INST_SPACE,
    INST_NOT_SPACE,
    INST_CLASS,
    INST_NCLASS,
    INST_BOL,
    INST_EOL,
    INST_JUMP,
    INST_SPLIT,
    INST_SAVE,
    INST_MATCH
} ReOp;

typedef struct {
    ReOp op;
    char c;
    int target1;
    int target2;
    int groupSlot;
    char* classData;
    int classLen;
} ReInst;

typedef struct {
    ReInst insts[MAX_RE_INSTS];
    int count;
    int groupCount; // total capture groups (1 = full match group 0)
} ReProg;

typedef struct {
    const char* pattern;
    int pos;
    int len;
    ReProg* prog;
    bool hasError;
    char errorMsg[128];
} ReParser;

static int emitInst(ReProg* prog, ReOp op) {
    if (prog->count >= MAX_RE_INSTS - 1) return -1;
    int idx = prog->count++;
    prog->insts[idx].op = op;
    prog->insts[idx].c = 0;
    prog->insts[idx].target1 = -1;
    prog->insts[idx].target2 = -1;
    prog->insts[idx].groupSlot = -1;
    prog->insts[idx].classData = NULL;
    prog->insts[idx].classLen = 0;
    return idx;
}

static bool matchClassChar(const char* data, int len, bool negated, char c) {
    if (c == '\0') return false;
    bool matched = false;
    int i = 0;
    while (i < len && !matched) {
        if (data[i] == '\\' && i + 1 < len) {
            char esc = data[i + 1];
            if (esc == 'd') matched = (c >= '0' && c <= '9');
            else if (esc == 'D') matched = !(c >= '0' && c <= '9');
            else if (esc == 'w') matched = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_');
            else if (esc == 'W') matched = !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_');
            else if (esc == 's') matched = (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v');
            else if (esc == 'S') matched = !(c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v');
            else if (esc == 't') matched = (c == '\t');
            else if (esc == 'n') matched = (c == '\n');
            else if (esc == 'r') matched = (c == '\r');
            else matched = (c == esc);
            i += 2;
        } else if (i + 2 < len && data[i + 1] == '-' && data[i + 2] != ']') {
            unsigned char c1 = (unsigned char)data[i];
            unsigned char c2 = (unsigned char)data[i + 2];
            unsigned char ch = (unsigned char)c;
            if (ch >= c1 && ch <= c2) matched = true;
            i += 3;
        } else {
            if (c == data[i]) matched = true;
            i++;
        }
    }
    return negated ? !matched : matched;
}

// Forward declaration of parser
static bool parseAlternation(ReParser* p);

static bool parseAtom(ReParser* p) {
    if (p->pos >= p->len) return false;
    char c = p->pattern[p->pos];

    if (c == '^') {
        p->pos++;
        emitInst(p->prog, INST_BOL);
        return true;
    }
    if (c == '$') {
        p->pos++;
        emitInst(p->prog, INST_EOL);
        return true;
    }
    if (c == '.') {
        p->pos++;
        emitInst(p->prog, INST_DOT);
        return true;
    }
    if (c == '\\') {
        p->pos++;
        if (p->pos >= p->len) {
            emitInst(p->prog, INST_CHAR);
            p->prog->insts[p->prog->count - 1].c = '\\';
            return true;
        }
        char esc = p->pattern[p->pos++];
        if (esc == 'd') emitInst(p->prog, INST_DIGIT);
        else if (esc == 'D') emitInst(p->prog, INST_NOT_DIGIT);
        else if (esc == 'w') emitInst(p->prog, INST_WORD);
        else if (esc == 'W') emitInst(p->prog, INST_NOT_WORD);
        else if (esc == 's') emitInst(p->prog, INST_SPACE);
        else if (esc == 'S') emitInst(p->prog, INST_NOT_SPACE);
        else if (esc == 't') { int idx = emitInst(p->prog, INST_CHAR); p->prog->insts[idx].c = '\t'; }
        else if (esc == 'n') { int idx = emitInst(p->prog, INST_CHAR); p->prog->insts[idx].c = '\n'; }
        else if (esc == 'r') { int idx = emitInst(p->prog, INST_CHAR); p->prog->insts[idx].c = '\r'; }
        else { int idx = emitInst(p->prog, INST_CHAR); p->prog->insts[idx].c = esc; }
        return true;
    }
    if (c == '[') {
        p->pos++;
        bool isNeg = false;
        if (p->pos < p->len && p->pattern[p->pos] == '^') {
            isNeg = true;
            p->pos++;
        }
        int start = p->pos;
        if (p->pos < p->len && p->pattern[p->pos] == ']') p->pos++;
        while (p->pos < p->len && p->pattern[p->pos] != ']') {
            if (p->pattern[p->pos] == '\\' && p->pos + 1 < p->len) p->pos += 2;
            else p->pos++;
        }
        int classLen = p->pos - start;
        char* cdata = (char*)malloc(classLen + 1);
        if (cdata) {
            memcpy(cdata, p->pattern + start, classLen);
            cdata[classLen] = '\0';
        }
        if (p->pos < p->len && p->pattern[p->pos] == ']') p->pos++;
        int idx = emitInst(p->prog, isNeg ? INST_NCLASS : INST_CLASS);
        p->prog->insts[idx].classData = cdata;
        p->prog->insts[idx].classLen = classLen;
        return true;
    }
    if (c == '(') {
        p->pos++;
        bool capturing = true;
        if (p->pos + 1 < p->len && p->pattern[p->pos] == '?' && p->pattern[p->pos + 1] == ':') {
            capturing = false;
            p->pos += 2;
        }
        int groupIdx = -1;
        if (capturing) {
            groupIdx = p->prog->groupCount++;
            int startSave = emitInst(p->prog, INST_SAVE);
            p->prog->insts[startSave].groupSlot = 2 * groupIdx;
        }
        if (!parseAlternation(p)) return false;
        if (p->pos < p->len && p->pattern[p->pos] == ')') {
            p->pos++;
        }
        if (capturing) {
            int endSave = emitInst(p->prog, INST_SAVE);
            p->prog->insts[endSave].groupSlot = 2 * groupIdx + 1;
        }
        return true;
    }
    if (c == ')' || c == '|' || c == '*' || c == '+' || c == '?') {
        return false;
    }

    p->pos++;
    int idx = emitInst(p->prog, INST_CHAR);
    p->prog->insts[idx].c = c;
    return true;
}

static bool parsePiece(ReParser* p) {
    int atomStart = p->prog->count;
    if (!parseAtom(p)) return false;
    int atomEnd = p->prog->count;

    if (p->pos < p->len) {
        char q = p->pattern[p->pos];
        if (q == '*' || q == '+' || q == '?') {
            p->pos++;
            bool lazy = false;
            if (p->pos < p->len && p->pattern[p->pos] == '?') {
                lazy = true;
                p->pos++;
            }

            if (q == '?') {
                int splitIdx = emitInst(p->prog, INST_SPLIT);
                ReInst splitInst = p->prog->insts[splitIdx];
                for (int i = splitIdx; i > atomStart; i--) {
                    p->prog->insts[i] = p->prog->insts[i - 1];
                    if (p->prog->insts[i].target1 >= atomStart) p->prog->insts[i].target1++;
                    if (p->prog->insts[i].target2 >= atomStart) p->prog->insts[i].target2++;
                }
                splitInst.target1 = lazy ? (atomEnd + 1) : atomStart + 1;
                splitInst.target2 = lazy ? (atomStart + 1) : atomEnd + 1;
                p->prog->insts[atomStart] = splitInst;
            } else if (q == '*') {
                int splitIdx = emitInst(p->prog, INST_SPLIT);
                ReInst splitInst = p->prog->insts[splitIdx];
                for (int i = splitIdx; i > atomStart; i--) {
                    p->prog->insts[i] = p->prog->insts[i - 1];
                    if (p->prog->insts[i].target1 >= atomStart) p->prog->insts[i].target1++;
                    if (p->prog->insts[i].target2 >= atomStart) p->prog->insts[i].target2++;
                }
                int jumpIdx = emitInst(p->prog, INST_JUMP);
                p->prog->insts[jumpIdx].target1 = atomStart;

                splitInst.target1 = lazy ? (jumpIdx + 1) : atomStart + 1;
                splitInst.target2 = lazy ? (atomStart + 1) : jumpIdx + 1;
                p->prog->insts[atomStart] = splitInst;
            } else if (q == '+') {
                int splitIdx = emitInst(p->prog, INST_SPLIT);
                p->prog->insts[splitIdx].target1 = lazy ? (splitIdx + 1) : atomStart;
                p->prog->insts[splitIdx].target2 = lazy ? atomStart : (splitIdx + 1);
            }
        }
    }
    return true;
}

static bool parseConcat(ReParser* p) {
    while (p->pos < p->len && p->pattern[p->pos] != '|' && p->pattern[p->pos] != ')') {
        if (!parsePiece(p)) break;
    }
    return true;
}

static bool parseAlternation(ReParser* p) {
    int startIdx = p->prog->count;
    parseConcat(p);
    while (p->pos < p->len && p->pattern[p->pos] == '|') {
        p->pos++;
        int branch1End = p->prog->count;
        int jumpIdx = emitInst(p->prog, INST_JUMP);
        int splitIdx = emitInst(p->prog, INST_SPLIT);
        ReInst splitInst = p->prog->insts[splitIdx];
        for (int i = splitIdx; i > startIdx; i--) {
            p->prog->insts[i] = p->prog->insts[i - 1];
            if (p->prog->insts[i].target1 >= startIdx) p->prog->insts[i].target1++;
            if (p->prog->insts[i].target2 >= startIdx) p->prog->insts[i].target2++;
        }
        splitInst.target1 = startIdx + 1;
        splitInst.target2 = branch1End + 2;
        p->prog->insts[startIdx] = splitInst;
        parseConcat(p);
        p->prog->insts[jumpIdx + 1].target1 = p->prog->count;
    }
    return true;
}

static bool compileRegex(const char* pattern, ReProg* outProg) {
    memset(outProg, 0, sizeof(ReProg));
    outProg->groupCount = 1; // group 0 is full match

    int saveStart = emitInst(outProg, INST_SAVE);
    outProg->insts[saveStart].groupSlot = 0;

    ReParser p;
    p.pattern = pattern;
    p.pos = 0;
    p.len = (int)strlen(pattern);
    p.prog = outProg;
    p.hasError = false;

    parseAlternation(&p);

    int saveEnd = emitInst(outProg, INST_SAVE);
    outProg->insts[saveEnd].groupSlot = 1;

    emitInst(outProg, INST_MATCH);
    return true;
}

static void freeProg(ReProg* prog) {
    for (int i = 0; i < prog->count; i++) {
        if (prog->insts[i].classData != NULL) {
            free(prog->insts[i].classData);
            prog->insts[i].classData = NULL;
        }
    }
}

#define RE_CACHE_SIZE 64

typedef struct {
    char pattern[128];
    ReProg prog;
    bool inUse;
} ReCacheEntry;

static ReCacheEntry s_reCache[RE_CACHE_SIZE];
static int s_reCacheCount = 0;
static int s_reCacheMru1 = -1;
static int s_reCacheMru2 = -1;

static inline char getPatternFirstLiteral(const ReProg* prog) {
    if (prog == NULL || prog->count < 2) return 0;
    int idx = 0;
    while (idx < prog->count && prog->insts[idx].op == INST_SAVE) {
        idx++;
    }
    if (idx < prog->count && prog->insts[idx].op == INST_CHAR) {
        return prog->insts[idx].c;
    }
    return 0;
}

static const ReProg* getOrCreateRegex(const char* pattern, ReProg* fallbackProg, bool* outNeedFree) {
    if (s_reCacheMru1 >= 0 && s_reCacheMru1 < s_reCacheCount &&
        s_reCache[s_reCacheMru1].inUse &&
        strcmp(s_reCache[s_reCacheMru1].pattern, pattern) == 0) {
        *outNeedFree = false;
        return &s_reCache[s_reCacheMru1].prog;
    }
    if (s_reCacheMru2 >= 0 && s_reCacheMru2 < s_reCacheCount &&
        s_reCache[s_reCacheMru2].inUse &&
        strcmp(s_reCache[s_reCacheMru2].pattern, pattern) == 0) {
        int tmp = s_reCacheMru1;
        s_reCacheMru1 = s_reCacheMru2;
        s_reCacheMru2 = tmp;
        *outNeedFree = false;
        return &s_reCache[s_reCacheMru1].prog;
    }
    size_t patLen = strlen(pattern);
    if (patLen < sizeof(s_reCache[0].pattern)) {
        for (int i = 0; i < s_reCacheCount; i++) {
            if (s_reCache[i].inUse && strcmp(s_reCache[i].pattern, pattern) == 0) {
                s_reCacheMru2 = s_reCacheMru1;
                s_reCacheMru1 = i;
                *outNeedFree = false;
                return &s_reCache[i].prog;
            }
        }
        if (s_reCacheCount < RE_CACHE_SIZE) {
            int slot = s_reCacheCount++;
            if (compileRegex(pattern, &s_reCache[slot].prog)) {
                strcpy(s_reCache[slot].pattern, pattern);
                s_reCache[slot].inUse = true;
                s_reCacheMru2 = s_reCacheMru1;
                s_reCacheMru1 = slot;
                *outNeedFree = false;
                return &s_reCache[slot].prog;
            }
            s_reCacheCount--;
            return NULL;
        }
    }
    if (!compileRegex(pattern, fallbackProg)) return NULL;
    *outNeedFree = true;
    return fallbackProg;
}

static bool matchRecursive(const ReProg* prog, int pc, const char* text, int textLen, int tpos, int* saves) {
    while (pc < prog->count) {
        const ReInst* inst = &prog->insts[pc];
        switch (inst->op) {
            case INST_MATCH:
                return true;
            case INST_BOL:
                if (tpos != 0) return false;
                pc++;
                break;
            case INST_EOL:
                if (tpos != textLen) return false;
                pc++;
                break;
            case INST_CHAR:
                if (tpos >= textLen || text[tpos] != inst->c) return false;
                tpos++;
                pc++;
                break;
            case INST_DOT:
                if (tpos >= textLen || text[tpos] == '\n') return false;
                tpos++;
                pc++;
                break;
            case INST_DIGIT:
                if (tpos >= textLen || text[tpos] < '0' || text[tpos] > '9') return false;
                tpos++;
                pc++;
                break;
            case INST_NOT_DIGIT:
                if (tpos >= textLen || (text[tpos] >= '0' && text[tpos] <= '9')) return false;
                tpos++;
                pc++;
                break;
            case INST_WORD:
                if (tpos >= textLen) return false;
                { char c = text[tpos];
                  if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return false;
                }
                tpos++;
                pc++;
                break;
            case INST_NOT_WORD:
                if (tpos >= textLen) return false;
                { char c = text[tpos];
                  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') return false;
                }
                tpos++;
                pc++;
                break;
            case INST_SPACE:
                if (tpos >= textLen) return false;
                { char c = text[tpos];
                  if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') return false;
                }
                tpos++;
                pc++;
                break;
            case INST_NOT_SPACE:
                if (tpos >= textLen) return false;
                { char c = text[tpos];
                  if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') return false;
                }
                tpos++;
                pc++;
                break;
            case INST_CLASS:
            case INST_NCLASS:
                if (tpos >= textLen) return false;
                if (!matchClassChar(inst->classData, inst->classLen, inst->op == INST_NCLASS, text[tpos])) return false;
                tpos++;
                pc++;
                break;
            case INST_SAVE: {
                int oldVal = saves[inst->groupSlot];
                saves[inst->groupSlot] = tpos;
                if (matchRecursive(prog, pc + 1, text, textLen, tpos, saves)) {
                    return true;
                }
                saves[inst->groupSlot] = oldVal;
                return false;
            }
            case INST_JUMP:
                pc = inst->target1;
                break;
            case INST_SPLIT: {
                if (matchRecursive(prog, inst->target1, text, textLen, tpos, saves)) {
                    return true;
                }
                return matchRecursive(prog, inst->target2, text, textLen, tpos, saves);
            }
            default:
                return false;
        }
    }
    return false;
}

static ObjRegexMatch* executeMatch(const char* pattern, ObjString* textStr, bool matchOnly) {
    ReProg fallback;
    bool needFree = false;
    const ReProg* prog = getOrCreateRegex(pattern, &fallback, &needFree);
    if (!prog) return NULL;

    const char* text = objStringChars(textStr);
    int textLen = textStr->length;
    int saves[MAX_RE_GROUPS * 2];
    for (int i = 0; i < MAX_RE_GROUPS * 2; i++) saves[i] = -1;

    bool found = false;
    int maxPos = matchOnly ? 0 : textLen;
    char firstLit = matchOnly ? 0 : getPatternFirstLiteral(prog);

    int pos = 0;
    while (pos <= maxPos) {
        if (firstLit != 0) {
            const char* hit = (const char*)memchr(text + pos, firstLit, (size_t)(textLen - pos));
            if (!hit) break;
            pos = (int)(hit - text);
            if (pos > maxPos) break;
        }
        for (int i = 0; i < MAX_RE_GROUPS * 2; i++) saves[i] = -1;
        if (matchRecursive(prog, 0, text, textLen, pos, saves)) {
            found = true;
            break;
        }
        pos++;
    }

    if (!found) {
        if (needFree) freeProg(&fallback);
        return NULL;
    }

    int groupCount = prog->groupCount;
    ObjRegexMatch* match = newRegexMatch(textStr, groupCount);
    push(OBJ_VAL(match));

    for (int i = 0; i < groupCount; i++) {
        int s = saves[2 * i];
        int e = saves[2 * i + 1];
        match->starts[i] = s;
        match->ends[i] = e;
        if (s >= 0 && e >= s && e <= textLen) {
            match->groups[i] = copyString(text + s, e - s);
        } else {
            match->groups[i] = NULL;
        }
    }

    if (needFree) freeProg(&fallback);
    pop();
    return match;
}

// =============================================================================
// Regex Match Object Method Dispatcher
// =============================================================================

bool callRegexMatchMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjRegexMatch* m = AS_REGEX_MATCH(receiver);

    if (strcmp(methodName, "group") == 0) {
        int idx = 0;
        if (argCount > 0 && IS_INT(args[0])) {
            idx = (int)AS_INT(args[0]);
        }
        if (idx < 0 || idx >= m->groupCount || m->groups[idx] == NULL) {
            *outResult = NONE_VAL;
        } else {
            *outResult = OBJ_VAL(m->groups[idx]);
        }
        return true;
    }

    if (strcmp(methodName, "groups") == 0) {
        ObjList* list = newList();
        push(OBJ_VAL(list));
        for (int i = 1; i < m->groupCount; i++) {
            if (m->groups[i] != NULL) {
                listAppend(list, OBJ_VAL(m->groups[i]));
            } else {
                listAppend(list, NONE_VAL);
            }
        }
        pop();
        *outResult = OBJ_VAL(list);
        return true;
    }

    if (strcmp(methodName, "span") == 0) {
        int idx = 0;
        if (argCount > 0 && IS_INT(args[0])) {
            idx = (int)AS_INT(args[0]);
        }
        ObjList* list = newList();
        push(OBJ_VAL(list));
        int s = (idx >= 0 && idx < m->groupCount) ? m->starts[idx] : -1;
        int e = (idx >= 0 && idx < m->groupCount) ? m->ends[idx] : -1;
        listAppend(list, INT_VAL(s));
        listAppend(list, INT_VAL(e));
        pop();
        *outResult = OBJ_VAL(list);
        return true;
    }

    if (strcmp(methodName, "start") == 0) {
        int idx = (argCount > 0 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
        int s = (idx >= 0 && idx < m->groupCount) ? m->starts[idx] : -1;
        *outResult = INT_VAL(s);
        return true;
    }

    if (strcmp(methodName, "end") == 0) {
        int idx = (argCount > 0 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 0;
        int e = (idx >= 0 && idx < m->groupCount) ? m->ends[idx] : -1;
        *outResult = INT_VAL(e);
        return true;
    }

    if (strcmp(methodName, "string") == 0) {
        *outResult = OBJ_VAL(m->string);
        return true;
    }

    if (strcmp(methodName, "__str__") == 0 || strcmp(methodName, "__repr__") == 0) {
        char* str = objectToStringAlloc(receiver);
        ObjString* res = copyString(str, (int)strlen(str));
        free(str);
        *outResult = OBJ_VAL(res);
        return true;
    }

    return false;
}

// =============================================================================
// re Module Native Functions
// =============================================================================

static Value reMatchNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("re.match(pattern, string) requires 2 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    ObjString* textStr = AS_STRING(args[1]);
    ObjRegexMatch* m = executeMatch(pattern, textStr, true);
    if (!m) return NONE_VAL;
    return OBJ_VAL(m);
}

static Value reSearchNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("re.search(pattern, string) requires 2 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    ObjString* textStr = AS_STRING(args[1]);
    ObjRegexMatch* m = executeMatch(pattern, textStr, false);
    if (!m) return NONE_VAL;
    return OBJ_VAL(m);
}

static Value reFindallNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("re.findall(pattern, string) requires 2 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    ObjString* textStr = AS_STRING(args[1]);
    const char* text = objStringChars(textStr);
    int textLen = textStr->length;

    ReProg fallback;
    bool needFree = false;
    const ReProg* prog = getOrCreateRegex(pattern, &fallback, &needFree);
    if (!prog) return OBJ_VAL(newList());

    ObjList* result = newList();
    push(OBJ_VAL(result));

    int saves[MAX_RE_GROUPS * 2];
    int pos = 0;
    while (pos <= textLen) {
        for (int i = 0; i < MAX_RE_GROUPS * 2; i++) saves[i] = -1;
        if (matchRecursive(prog, 0, text, textLen, pos, saves)) {
            int matchStart = saves[0];
            int matchEnd = saves[1];
            if (matchEnd < matchStart) break;

            if (prog->groupCount == 1) {
                // No capture groups, return full match
                ObjString* item = copyString(text + matchStart, matchEnd - matchStart);
                listAppend(result, OBJ_VAL(item));
            } else if (prog->groupCount == 2) {
                // 1 capture group, return group 1
                int gStart = saves[2];
                int gEnd = saves[3];
                if (gStart >= 0 && gEnd >= gStart) {
                    ObjString* item = copyString(text + gStart, gEnd - gStart);
                    listAppend(result, OBJ_VAL(item));
                } else {
                    listAppend(result, OBJ_VAL(copyString("", 0)));
                }
            } else {
                // Multiple capture groups: return list of strings
                ObjList* gList = newList();
                push(OBJ_VAL(gList));
                for (int g = 1; g < prog->groupCount; g++) {
                    int gStart = saves[2 * g];
                    int gEnd = saves[2 * g + 1];
                    if (gStart >= 0 && gEnd >= gStart) {
                        listAppend(gList, OBJ_VAL(copyString(text + gStart, gEnd - gStart)));
                    } else {
                        listAppend(gList, OBJ_VAL(copyString("", 0)));
                    }
                }
                pop(); // gList
                listAppend(result, OBJ_VAL(gList));
            }

            pos = (matchEnd > pos) ? matchEnd : (pos + 1);
        } else {
            pos++;
        }
    }

    if (needFree) freeProg(&fallback);
    pop(); // result
    return OBJ_VAL(result);
}

static Value reSubNative(int argc, Value* args) {
    if (argc < 3 || !IS_STRING(args[0]) || !IS_STRING(args[1]) || !IS_STRING(args[2])) {
        runtimeError("re.sub(pattern, repl, string) requires 3 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    const char* repl = AS_CSTRING(args[1]);
    ObjString* textStr = AS_STRING(args[2]);
    const char* text = objStringChars(textStr);
    int textLen = textStr->length;
    int replLen = (int)strlen(repl);

    ReProg fallback;
    bool needFree = false;
    const ReProg* prog = getOrCreateRegex(pattern, &fallback, &needFree);
    if (!prog) return OBJ_VAL(textStr);

    char stackBuf[512];
    size_t cap = 512;
    char* buf = stackBuf;
    bool isHeap = false;
    if (textLen + replLen + 128 > (int)cap) {
        cap = (size_t)(textLen + replLen + 128);
        buf = (char*)malloc(cap);
        isHeap = true;
    }
    size_t outLen = 0;

#define RE_ENSURE_CAP(needed) do { \
    if (outLen + (size_t)(needed) >= cap) { \
        cap = (outLen + (size_t)(needed) + 128) * 2; \
        if (isHeap) { \
            buf = (char*)realloc(buf, cap); \
        } else { \
            char* newBuf = (char*)malloc(cap); \
            memcpy(newBuf, buf, outLen); \
            buf = newBuf; \
            isHeap = true; \
        } \
    } \
} while (0)

    char firstLit = getPatternFirstLiteral(prog);
    int saves[MAX_RE_GROUPS * 2];
    int pos = 0;
    while (pos < textLen) {
        if (firstLit != 0) {
            const char* hit = (const char*)memchr(text + pos, firstLit, (size_t)(textLen - pos));
            if (!hit) {
                int rem = textLen - pos;
                if (rem > 0) {
                    RE_ENSURE_CAP(rem + 1);
                    memcpy(buf + outLen, text + pos, (size_t)rem);
                    outLen += (size_t)rem;
                }
                pos = textLen;
                break;
            }
            int skip = (int)(hit - (text + pos));
            if (skip > 0) {
                RE_ENSURE_CAP(skip + 1);
                memcpy(buf + outLen, text + pos, (size_t)skip);
                outLen += (size_t)skip;
                pos = (int)(hit - text);
            }
        }
        for (int i = 0; i < MAX_RE_GROUPS * 2; i++) saves[i] = -1;
        if (matchRecursive(prog, 0, text, textLen, pos, saves)) {
            int matchStart = saves[0];
            int matchEnd = saves[1];
            if (matchEnd <= matchStart && matchEnd == pos) {
                RE_ENSURE_CAP(2);
                buf[outLen++] = text[pos++];
                continue;
            }
            if (matchStart > pos) {
                int preLen = matchStart - pos;
                RE_ENSURE_CAP(preLen + 1);
                memcpy(buf + outLen, text + pos, (size_t)preLen);
                outLen += (size_t)preLen;
            }
            if (replLen > 0) {
                RE_ENSURE_CAP(replLen + 1);
                memcpy(buf + outLen, repl, (size_t)replLen);
                outLen += (size_t)replLen;
            }
            pos = matchEnd;
        } else {
            RE_ENSURE_CAP(2);
            buf[outLen++] = text[pos++];
        }
    }
#undef RE_ENSURE_CAP
    buf[outLen] = '\0';
    if (needFree) freeProg(&fallback);
    ObjString* resStr = isHeap ? takeString(buf, (int)outLen) : copyString(buf, (int)outLen);
    return OBJ_VAL(resStr);
}

static Value reSplitNative(int argc, Value* args) {
    if (argc < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("re.split(pattern, string) requires 2 string arguments.");
        return NONE_VAL;
    }
    const char* pattern = AS_CSTRING(args[0]);
    ObjString* textStr = AS_STRING(args[1]);
    const char* text = objStringChars(textStr);
    int textLen = textStr->length;

    ReProg fallback;
    bool needFree = false;
    const ReProg* prog = getOrCreateRegex(pattern, &fallback, &needFree);
    if (!prog) return OBJ_VAL(newList());

    ObjList* result = newList();
    push(OBJ_VAL(result));

    int saves[MAX_RE_GROUPS * 2];
    int lastPos = 0;
    int pos = 0;
    while (pos <= textLen) {
        for (int i = 0; i < MAX_RE_GROUPS * 2; i++) saves[i] = -1;
        if (matchRecursive(prog, 0, text, textLen, pos, saves)) {
            int matchStart = saves[0];
            int matchEnd = saves[1];
            if (matchEnd < matchStart) break;

            listAppend(result, OBJ_VAL(copyString(text + lastPos, matchStart - lastPos)));
            lastPos = matchEnd;
            pos = (matchEnd > pos) ? matchEnd : (pos + 1);
        } else {
            pos++;
        }
    }
    listAppend(result, OBJ_VAL(copyString(text + lastPos, textLen - lastPos)));

    if (needFree) freeProg(&fallback);
    pop();
    return OBJ_VAL(result);
}

static Value reEscapeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return OBJ_VAL(copyString("", 0));
    const char* s = AS_CSTRING(args[0]);
    int len = (int)strlen(s);
    char* buf = (char*)malloc(len * 2 + 1);
    int outLen = 0;
    for (int i = 0; i < len; i++) {
        char c = s[i];
        if (strchr(".^$*+?{}[]\\|()", c) != NULL) {
            buf[outLen++] = '\\';
        }
        buf[outLen++] = c;
    }
    buf[outLen] = '\0';
    ObjString* res = copyString(buf, outLen);
    free(buf);
    return OBJ_VAL(res);
}

void registerBuiltinRe(void) {
    ObjModule* reMod = getOrCreateModule("re");
    defineNativeInTable(&reMod->globals, "match", reMatchNative, 2);
    defineNativeInTable(&reMod->globals, "search", reSearchNative, 2);
    defineNativeInTable(&reMod->globals, "findall", reFindallNative, 2);
    defineNativeInTable(&reMod->globals, "sub", reSubNative, 3);
    defineNativeInTable(&reMod->globals, "split", reSplitNative, 2);
    defineNativeInTable(&reMod->globals, "escape", reEscapeNative, 1);
}
