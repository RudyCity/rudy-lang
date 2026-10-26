#include "rudy/core/exceptions.h"
#include "rudy/stdlib/builtin.h"
#include "rudy/stdlib/builtin_internal.h"
#include "rudy/core/diagnostic.h"
#include "rudy/runtime/vm_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static Value tbFormatExc(int argCount, Value* args) {
    (void)argCount; (void)args;
    Value exVal = vmGetActiveException();
    if (IS_NONE(exVal)) {
        return OBJ_VAL(copyString("NoneType: None\n", 15));
    }

    char buf[4096];
    buf[0] = '\0';
    strcat(buf, "Traceback (most recent call last):\n");

    Value tbVal = vmGetLastTraceback();
    if (IS_LIST(tbVal)) {
        ObjList* list = AS_LIST(tbVal);
        for (int i = list->items.count - 1; i >= 0; i--) {
            Value item = list->items.values[i];
            if (IS_DICT(item)) {
                ObjDict* d = AS_DICT(item);
                Value fileVal, lineVal, nameVal;
                dictGet(d, OBJ_VAL(copyString("file", 4)), &fileVal);
                dictGet(d, OBJ_VAL(copyString("line", 4)), &lineVal);
                dictGet(d, OBJ_VAL(copyString("name", 4)), &nameVal);

                const char* f = IS_STRING(fileVal) ? AS_CSTRING(fileVal) : "<script>";
                int l = IS_INT(lineVal) ? (int)AS_INT(lineVal) : 0;
                const char* n = IS_STRING(nameVal) ? AS_CSTRING(nameVal) : "?";

                char lineBuf[256];
                snprintf(lineBuf, sizeof(lineBuf), "  File \"%s\", line %d, in %s\n", f, l, n);
                strncat(buf, lineBuf, sizeof(buf) - strlen(buf) - 1);
            }
        }
    }

    char* exStr = valueToStringAlloc(exVal);
    if (exStr) {
        strncat(buf, exStr, sizeof(buf) - strlen(buf) - 1);
        strncat(buf, "\n", sizeof(buf) - strlen(buf) - 1);
        free(exStr);
    }

    if (IS_INSTANCE(exVal)) {
        ObjInstance* inst = AS_INSTANCE(exVal);
        Value notesVal;
        if (tableGet(&inst->fields, copyString("__notes__", 9), &notesVal) && IS_LIST(notesVal)) {
            ObjList* notes = AS_LIST(notesVal);
            for (int i = 0; i < notes->items.count; i++) {
                char* noteStr = valueToStringAlloc(notes->items.values[i]);
                if (noteStr) {
                    strncat(buf, "  = Note: ", sizeof(buf) - strlen(buf) - 1);
                    strncat(buf, noteStr, sizeof(buf) - strlen(buf) - 1);
                    strncat(buf, "\n", sizeof(buf) - strlen(buf) - 1);
                    free(noteStr);
                }
            }
        }
    }

    return OBJ_VAL(copyString(buf, (int)strlen(buf)));
}

static Value tbPrintExc(int argCount, Value* args) {
    Value formatted = tbFormatExc(argCount, args);
    if (IS_STRING(formatted)) {
        fprintf(stderr, "%s", AS_CSTRING(formatted));
    }
    return NONE_VAL;
}

static Value tbFormatStack(int argCount, Value* args) {
    (void)argCount; (void)args;
    ObjList* list = newList();
    push(OBJ_VAL(list));

    const char* curFile = diagnosticGetCurrentFile();
    if (!curFile || curFile[0] == '\0') curFile = "<script>";

    for (int i = 0; i < vm.frameCount; i++) {
        CallFrame* frame = &vm.frames[i];
        ObjFunction* fn = frame->closure ? frame->closure->function : NULL;
        if (!fn) continue;
        size_t instruction = (frame->ip > fn->chunk.code) ? (frame->ip - fn->chunk.code - 1) : 0;
        int line = (instruction < (size_t)fn->chunk.count) ? fn->chunk.lines[instruction] : 0;
        const char* fnName = fn->name ? objStringChars(fn->name) : "<script>";

        char lineBuf[256];
        snprintf(lineBuf, sizeof(lineBuf), "  File \"%s\", line %d, in %s\n", curFile, line, fnName);
        listAppend(list, OBJ_VAL(copyString(lineBuf, (int)strlen(lineBuf))));
    }

    pop();
    return OBJ_VAL(list);
}

static Value tbPrintStack(int argCount, Value* args) {
    (void)argCount; (void)args;
    Value stackList = tbFormatStack(0, NULL);
    if (IS_LIST(stackList)) {
        ObjList* list = AS_LIST(stackList);
        for (int i = 0; i < list->items.count; i++) {
            if (IS_STRING(list->items.values[i])) {
                fprintf(stderr, "%s", AS_CSTRING(list->items.values[i]));
            }
        }
    }
    return NONE_VAL;
}

static Value tbExtractTb(int argCount, Value* args) {
    if (argCount > 0 && IS_LIST(args[0])) return args[0];
    return vmGetLastTraceback();
}

static Value tbExtractStack(int argCount, Value* args) {
    return tbFormatStack(argCount, args);
}

void registerBuiltinTraceback(void) {
    ObjModule* tbMod = getOrCreateModule("traceback");
    defineNativeInTable(&tbMod->globals, "format_exc", tbFormatExc, -1);
    defineNativeInTable(&tbMod->globals, "print_exc", tbPrintExc, -1);
    defineNativeInTable(&tbMod->globals, "format_stack", tbFormatStack, -1);
    defineNativeInTable(&tbMod->globals, "print_stack", tbPrintStack, -1);
    defineNativeInTable(&tbMod->globals, "extract_tb", tbExtractTb, -1);
    defineNativeInTable(&tbMod->globals, "extract_stack", tbExtractStack, -1);
}
