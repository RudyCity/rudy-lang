#include "rudy/stdlib/builtin_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// =============================================================================
// Native argparse Module for Rudy
// =============================================================================

static ObjClass* getNamespaceClass(void) {
    ObjModule* mod = getOrCreateModule("argparse");
    ObjString* name = copyString("Namespace", 9);
    Value classVal;
    if (tableGet(&mod->globals, name, &classVal) && IS_CLASS(classVal)) {
        return AS_CLASS(classVal);
    }
    ObjClass* klass = newClass(name);
    push(OBJ_VAL(klass));
    tableSet(&mod->globals, name, OBJ_VAL(klass));
    pop();
    return klass;
}

static ObjInstance* newNamespaceInstance(void) {
    return newInstance(getNamespaceClass());
}

static Value builtinNamespace(int argCount, Value* args) {
    ObjInstance* inst = newNamespaceInstance();
    push(OBJ_VAL(inst)); /* P1-4: root the instance across grow-triggered GC */
    if (argCount == 1 && IS_DICT(args[0])) {
        ObjDict* dict = AS_DICT(args[0]);
        for (int i = 0; i < dict->capacity; i++) {
            DictEntry* e = &dict->entries[i];
            if (!e->isOccupied || !IS_STRING(e->key)) continue;
            ObjString* key = AS_STRING(e->key);
            /* P1-4 adaptation: fieldKeys starts NULL (exact-fit heap
             * storage); grow-on-demand helper replaces direct slot writes. */
            if (inst->fieldCount < 64 && instanceDefineField(inst, key, e->value)) {
                gcWriteBarrier((Obj*)inst, e->value);
            }
        }
    }
    pop();
    return OBJ_VAL(inst);
}

static Value builtinArgumentParser(int argCount, Value* args) {
    ObjString* prog = (argCount > 0 && IS_STRING(args[0])) ? AS_STRING(args[0]) : copyString("rudy", 4);
    ObjString* desc = (argCount > 1 && IS_STRING(args[1])) ? AS_STRING(args[1]) : copyString("", 0);
    ObjString* epilog = (argCount > 2 && IS_STRING(args[2])) ? AS_STRING(args[2]) : copyString("", 0);
    return OBJ_VAL(newArgParser(prog, desc, epilog));
}

// =============================================================================
// ArgParser Method Dispatcher
// =============================================================================

bool callArgParserMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    ObjArgParser* p = AS_ARG_PARSER(receiver);

    if (strcmp(methodName, "add_argument") == 0) {
        if (p->argCount >= p->argCapacity) {
            int oldCap = p->argCapacity;
            p->argCapacity = (oldCap < 8) ? 8 : oldCap * 2;
            p->args = GROW_ARRAY(ArgDef, p->args, oldCap, p->argCapacity);
        }

        ArgDef* def = &p->args[p->argCount];
        memset(def, 0, sizeof(ArgDef));
        strcpy(def->action, "store");
        def->defaultVal = NONE_VAL;
        def->required = false;
        def->isPositional = true;
        p->argCount++;

        ObjDict* kwDict = NULL;
        if (argCount > 0 && IS_DICT(args[argCount - 1])) {
            kwDict = AS_DICT(args[argCount - 1]);
            argCount--;
        }

        // Process flags / positional names
        for (int i = 0; i < argCount; i++) {
            if (!IS_STRING(args[i])) continue;
            const char* s = AS_CSTRING(args[i]);
            if (s[0] == '-' && s[1] == '-') {
                strncpy(def->longFlag, s, sizeof(def->longFlag) - 1);
                def->isPositional = false;
            } else if (s[0] == '-') {
                strncpy(def->shortFlag, s, sizeof(def->shortFlag) - 1);
                def->isPositional = false;
            } else {
                strncpy(def->name, s, sizeof(def->name) - 1);
            }
        }

        // Determine destination name
        if (def->name[0] == '\0') {
            if (def->longFlag[0] != '\0') {
                const char* src = def->longFlag + 2;
                int di = 0;
                while (*src && di < (int)sizeof(def->name) - 1) {
                    def->name[di++] = (*src == '-') ? '_' : *src;
                    src++;
                }
                def->name[di] = '\0';
            } else if (def->shortFlag[0] != '\0') {
                strncpy(def->name, def->shortFlag + 1, sizeof(def->name) - 1);
            }
        }

        // Process kwargs
        if (kwDict != NULL) {
            Value val;
            if (dictGetByCString(kwDict, "dest", &val) && IS_STRING(val)) {
                strncpy(def->name, AS_CSTRING(val), sizeof(def->name) - 1);
            }
            if (dictGetByCString(kwDict, "action", &val) && IS_STRING(val)) {
                strncpy(def->action, AS_CSTRING(val), sizeof(def->action) - 1);
                if (strcmp(def->action, "store_true") == 0) {
                    def->defaultVal = BOOL_VAL(false);
                } else if (strcmp(def->action, "store_false") == 0) {
                    def->defaultVal = BOOL_VAL(true);
                }
            }
            if (dictGetByCString(kwDict, "default", &val)) {
                def->defaultVal = val;
            }
            if (dictGetByCString(kwDict, "help", &val) && IS_STRING(val)) {
                strncpy(def->help, AS_CSTRING(val), sizeof(def->help) - 1);
            }
            if (dictGetByCString(kwDict, "required", &val) && IS_BOOL(val)) {
                def->required = AS_BOOL(val);
            }
            if (dictGetByCString(kwDict, "nargs", &val) && IS_STRING(val)) {
                strncpy(def->nargs, AS_CSTRING(val), sizeof(def->nargs) - 1);
            }
            if (dictGetByCString(kwDict, "type", &val)) {
                if (IS_NATIVE(val) && AS_NATIVE(val)->name != NULL) {
                    strncpy(def->typeName, objStringChars(AS_NATIVE(val)->name), sizeof(def->typeName) - 1);
                } else if (IS_STRING(val)) {
                    strncpy(def->typeName, AS_CSTRING(val), sizeof(def->typeName) - 1);
                }
            }
            if (dictGetByCString(kwDict, "choices", &val) && IS_LIST(val)) {
                def->choices = AS_LIST(val);
            }
        }

        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "parse_args") == 0) {
        ObjList* rawArgs = NULL;

        if (argCount > 0 && IS_LIST(args[0])) {
            rawArgs = AS_LIST(args[0]);
        } else {
            // Get from sys.argv[1:]
            ObjModule* sysMod = getOrCreateModule("sys");
            Value argvVal;
            if (tableGet(&sysMod->globals, copyString("argv", 4), &argvVal) && IS_LIST(argvVal)) {
                ObjList* sysArgv = AS_LIST(argvVal);
                rawArgs = newList();
                push(OBJ_VAL(rawArgs));
                for (int i = 1; i < sysArgv->items.count; i++) {
                    listAppend(rawArgs, sysArgv->items.values[i]);
                }
                pop();
            }
        }

        if (rawArgs == NULL) {
            rawArgs = newList();
        }
        push(OBJ_VAL(rawArgs));

        ObjInstance* ns = newNamespaceInstance();
        push(OBJ_VAL(ns));

        // Initialize all destination variables with defaults
        for (int i = 0; i < p->argCount; i++) {
            ArgDef* def = &p->args[i];
            ObjString* key = copyString(def->name, (int)strlen(def->name));
            /* P1-4 adaptation: fieldKeys starts NULL (exact-fit heap
             * storage); grow-on-demand helper replaces direct slot writes. */
            if (ns->fieldCount < 64 && instanceDefineField(ns, key, def->defaultVal)) {
                gcWriteBarrier((Obj*)ns, def->defaultVal);
            }
        }

        int posArgIdx = 0;
        int i = 0;
        int totalRaw = rawArgs->items.count;

        while (i < totalRaw) {
            Value item = rawArgs->items.values[i];
            if (!IS_STRING(item)) { i++; continue; }
            const char* argStr = AS_CSTRING(item);

            if (argStr[0] == '-' && argStr[1] == '-') {
                // Long flag: --flag or --flag=val
                char flagName[64];
                const char* eq = strchr(argStr + 2, '=');
                const char* valStr = NULL;
                if (eq != NULL) {
                    int nlen = (int)(eq - argStr);
                    if (nlen >= (int)sizeof(flagName)) nlen = (int)sizeof(flagName) - 1;
                    strncpy(flagName, argStr, nlen);
                    flagName[nlen] = '\0';
                    valStr = eq + 1;
                } else {
                    strncpy(flagName, argStr, sizeof(flagName) - 1);
                }

                // Find matching ArgDef
                ArgDef* matched = NULL;
                for (int d = 0; d < p->argCount; d++) {
                    if (strcmp(p->args[d].longFlag, flagName) == 0) {
                        matched = &p->args[d];
                        break;
                    }
                }

                if (matched != NULL) {
                    if (strcmp(matched->action, "store_true") == 0) {
                        for (int f = 0; f < ns->fieldCount; f++) {
                            if (strcmp(objStringChars(ns->fieldKeys[f]), matched->name) == 0) {
                                ns->fieldVals[f] = BOOL_VAL(true);
                                break;
                            }
                        }
                    } else if (strcmp(matched->action, "store_false") == 0) {
                        for (int f = 0; f < ns->fieldCount; f++) {
                            if (strcmp(objStringChars(ns->fieldKeys[f]), matched->name) == 0) {
                                ns->fieldVals[f] = BOOL_VAL(false);
                                break;
                            }
                        }
                    } else {
                        // Store value
                        if (valStr == NULL && i + 1 < totalRaw && IS_STRING(rawArgs->items.values[i + 1])) {
                            valStr = AS_CSTRING(rawArgs->items.values[++i]);
                        }
                        if (valStr != NULL) {
                            Value parsed = OBJ_VAL(copyString(valStr, (int)strlen(valStr)));
                            if (strcmp(matched->typeName, "int") == 0) {
                                parsed = INT_VAL(strtoll(valStr, NULL, 10));
                            } else if (strcmp(matched->typeName, "float") == 0) {
                                parsed = FLOAT_VAL(strtod(valStr, NULL));
                            }
                            for (int f = 0; f < ns->fieldCount; f++) {
                                if (strcmp(objStringChars(ns->fieldKeys[f]), matched->name) == 0) {
                                    ns->fieldVals[f] = parsed;
                                    break;
                                }
                            }
                        }
                    }
                }
                i++;
            } else if (argStr[0] == '-' && argStr[1] != '\0') {
                // Short flag: -v or -v val
                ArgDef* matched = NULL;
                for (int d = 0; d < p->argCount; d++) {
                    if (strcmp(p->args[d].shortFlag, argStr) == 0) {
                        matched = &p->args[d];
                        break;
                    }
                }

                if (matched != NULL) {
                    if (strcmp(matched->action, "store_true") == 0) {
                        for (int f = 0; f < ns->fieldCount; f++) {
                            if (strcmp(objStringChars(ns->fieldKeys[f]), matched->name) == 0) {
                                ns->fieldVals[f] = BOOL_VAL(true);
                                break;
                            }
                        }
                    } else if (strcmp(matched->action, "store_false") == 0) {
                        for (int f = 0; f < ns->fieldCount; f++) {
                            if (strcmp(objStringChars(ns->fieldKeys[f]), matched->name) == 0) {
                                ns->fieldVals[f] = BOOL_VAL(false);
                                break;
                            }
                        }
                    } else {
                        const char* valStr = NULL;
                        if (i + 1 < totalRaw && IS_STRING(rawArgs->items.values[i + 1])) {
                            valStr = AS_CSTRING(rawArgs->items.values[++i]);
                        }
                        if (valStr != NULL) {
                            Value parsed = OBJ_VAL(copyString(valStr, (int)strlen(valStr)));
                            if (strcmp(matched->typeName, "int") == 0) {
                                parsed = INT_VAL(strtoll(valStr, NULL, 10));
                            } else if (strcmp(matched->typeName, "float") == 0) {
                                parsed = FLOAT_VAL(strtod(valStr, NULL));
                            }
                            for (int f = 0; f < ns->fieldCount; f++) {
                                if (strcmp(objStringChars(ns->fieldKeys[f]), matched->name) == 0) {
                                    ns->fieldVals[f] = parsed;
                                    break;
                                }
                            }
                        }
                    }
                }
                i++;
            } else {
                // Positional argument
                ArgDef* matched = NULL;
                int posCount = 0;
                for (int d = 0; d < p->argCount; d++) {
                    if (p->args[d].isPositional) {
                        if (posCount == posArgIdx) {
                            matched = &p->args[d];
                            break;
                        }
                        posCount++;
                    }
                }

                if (matched != NULL) {
                    Value parsed = OBJ_VAL(copyString(argStr, (int)strlen(argStr)));
                    if (strcmp(matched->typeName, "int") == 0) {
                        parsed = INT_VAL(strtoll(argStr, NULL, 10));
                    } else if (strcmp(matched->typeName, "float") == 0) {
                        parsed = FLOAT_VAL(strtod(argStr, NULL));
                    }
                    for (int f = 0; f < ns->fieldCount; f++) {
                        if (strcmp(objStringChars(ns->fieldKeys[f]), matched->name) == 0) {
                            ns->fieldVals[f] = parsed;
                            break;
                        }
                    }
                    posArgIdx++;
                }
                i++;
            }
        }

        pop(); // ns
        pop(); // rawArgs
        *outResult = OBJ_VAL(ns);
        return true;
    }

    if (strcmp(methodName, "print_help") == 0) {
        printf("usage: %s", p->prog ? objStringChars(p->prog) : "program");
        for (int i = 0; i < p->argCount; i++) {
            if (!p->args[i].isPositional) {
                if (p->args[i].shortFlag[0] != '\0') {
                    printf(" [%s]", p->args[i].shortFlag);
                } else if (p->args[i].longFlag[0] != '\0') {
                    printf(" [%s]", p->args[i].longFlag);
                }
            } else {
                printf(" %s", p->args[i].name);
            }
        }
        printf("\n\n");
        if (p->description && p->description->length > 0) {
            printf("%s\n\n", objStringChars(p->description));
        }
        printf("options:\n  -h, --help  show this help message and exit\n");
        for (int i = 0; i < p->argCount; i++) {
            ArgDef* def = &p->args[i];
            if (!def->isPositional) {
                printf("  %s%s%s  %s\n",
                       def->shortFlag[0] ? def->shortFlag : "",
                       (def->shortFlag[0] && def->longFlag[0]) ? ", " : "  ",
                       def->longFlag[0] ? def->longFlag : "",
                       def->help[0] ? def->help : "");
            }
        }
        if (p->epilog && p->epilog->length > 0) {
            printf("\n%s\n", objStringChars(p->epilog));
        }
        *outResult = NONE_VAL;
        return true;
    }

    if (strcmp(methodName, "format_help") == 0) {
        char buf[2048];
        int len = snprintf(buf, sizeof(buf), "usage: %s\n\n%s\n",
                           p->prog ? objStringChars(p->prog) : "program",
                           p->description ? objStringChars(p->description) : "");
        *outResult = OBJ_VAL(copyString(buf, len));
        return true;
    }

    if (strcmp(methodName, "error") == 0) {
        const char* msg = (argCount > 0 && IS_STRING(args[0])) ? AS_CSTRING(args[0]) : "unknown error";
        runtimeError("%s: error: %s", p->prog ? objStringChars(p->prog) : "program", msg);
        return false;
    }

    return false;
}

void registerBuiltinArgparse(void) {
    getNamespaceClass();
    ObjModule* mod = getOrCreateModule("argparse");
    defineNativeInTable(&mod->globals, "ArgumentParser", builtinArgumentParser, -1);
    defineNativeInTable(&mod->globals, "Namespace", builtinNamespace, -1);
}
