#include "rudy/stdlib/builtin_internal.h"
// ==========================================
// 13. Threading Module & Breakpoint Debugger
// ==========================================

#ifdef _WIN32
DWORD WINAPI threadWorkerWin32(LPVOID param) {
    ObjThread* t = (ObjThread*)param;
    // B3 GIL: acquire before touching VM
    EnterCriticalSection(VM_GIL);
    t->isAlive = true;

    if (IS_CLOSURE(t->target) || IS_FUNCTION(t->target)) {
        // Snapshot the main thread's execution context depth.
        // vmCall() will push a new frame on top; when the worker's run() finishes
        // via OP_RETURN, frameCount returns to savedFrameCount automatically.
        int savedFrameCount = vm.frameCount;
        Value* savedStackTop = vm.stackTop;
        int savedTryCount = vm.tryHandlerCount;

        ObjClosure* closure = IS_CLOSURE(t->target) ? AS_CLOSURE(t->target) : newClosure(AS_FUNCTION(t->target));
        push(OBJ_VAL(closure));
        int argCount = 0;
        if (IS_LIST(t->args)) {
            ObjList* l = AS_LIST(t->args);
            for (int i = 0; i < l->items.count; i++) {
                push(l->items.values[i]);
                argCount++;
            }
        }
        vmCall(closure, argCount);
        InterpretResult res = run(); // run until worker function returns

        if (res != INTERPRET_OK) {
            // On error, restore the main thread's context so the main run() can continue
            vm.frameCount = savedFrameCount;
            vm.stackTop = savedStackTop;
            vm.tryHandlerCount = savedTryCount;
        }
        // On success: OP_RETURN already restored frameCount and stackTop correctly
    }

    t->isAlive = false;
    LeaveCriticalSection(VM_GIL); // B3 GIL: release when done
    return 0;
}
#endif

static Value threadingThreadNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("threading.Thread(target, args) requires target function.");
        return NONE_VAL;
    }
    Value target = args[0];
    Value targs = (argc >= 2) ? args[1] : OBJ_VAL(newList());
    ObjThread* thread = newThread(target, targs);
    return OBJ_VAL(thread);
}

static Value threadingLockNative(int argc, Value* args) {
    (void)argc; (void)args;
    ObjLock* lock = newLock();
#ifdef _WIN32
    CRITICAL_SECTION* cs = (CRITICAL_SECTION*)malloc(sizeof(CRITICAL_SECTION));
    InitializeCriticalSection(cs);
    lock->mutex = cs;
#endif
    return OBJ_VAL(lock);
}

static Value builtinBreakpoint(int argc, Value* args) {
    (void)argc; (void)args;
    printf("\n[RUDY DEBUGGER (rdb)] Execution paused at breakpoint.\n");
    printf("Commands: 'c' (continue), 'p <var>' (print variable), 'l' (list frames), 'q' (quit)\n");

    char line[256];
    while (true) {
        printf("(rdb) ");
        fflush(stdout);
        if (fgets(line, sizeof(line), stdin) == NULL) break;
        line[strcspn(line, "\r\n")] = 0;

        if (strcmp(line, "c") == 0 || strcmp(line, "continue") == 0) {
            printf("Resuming execution...\n");
            break;
        } else if (strcmp(line, "q") == 0 || strcmp(line, "quit") == 0) {
            printf("Aborted by debugger.\n");
            exit(0);
        } else if (strcmp(line, "l") == 0 || strcmp(line, "list") == 0) {
            printf("Active Call Stack (%d frames):\n", vm.frameCount);
            for (int i = vm.frameCount - 1; i >= 0; i--) {
                ObjFunction* fn = vm.frames[i].closure->function;
                const char* fnName = fn->name ? objStringChars(fn->name) : "<top-level>";
                printf("  frame #%d: %s()\n", i, fnName);
            }
        } else if (strncmp(line, "p ", 2) == 0 || strncmp(line, "print ", 6) == 0) {
            const char* varName = line + (line[1] == ' ' ? 2 : 6);
            ObjString* key = copyString(varName, (int)strlen(varName));
            Value val;
            if (tableGet(&vm.globals, key, &val)) {
                printValue(val);
                printf("\n");
            } else {
                printf("Variable '%s' not found in globals.\n", varName);
            }
        } else if (strlen(line) > 0) {
            printf("Unknown debugger command: '%s'. Try 'c', 'p <var>', 'l', 'q'\n", line);
        }
    }
    return NONE_VAL;
}

// ==========================================
// 14. AsyncIO & Coroutines Module
// ==========================================

static Value asyncioSleepNative(int argc, Value* args) {
    double sec = (argc > 0 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
    if (sec > 0.0) {
#ifdef _WIN32
        Sleep((DWORD)(sec * 1000.0));
#else
        usleep((useconds_t)(sec * 1000000.0));
#endif
    }
    return NONE_VAL;
}

static Value asyncioCreateTaskNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("asyncio.create_task(coroutine, [args]) requires target function.");
        return NONE_VAL;
    }
    Value target = args[0];
    Value targs = (argc >= 2) ? args[1] : OBJ_VAL(newList());
    ObjTask* task = newTask(target, targs);
    return OBJ_VAL(task);
}

static Value asyncioRunNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("asyncio.run(coroutine) requires a task or coroutine function.");
        return NONE_VAL;
    }
    Value target = args[0];
    if (IS_TASK(target)) {
        ObjTask* task = AS_TASK(target);
        if (task->isDone) return task->result;
        if (IS_CLOSURE(task->target) || IS_FUNCTION(task->target)) {
            ObjClosure* closure = IS_CLOSURE(task->target) ? AS_CLOSURE(task->target) : newClosure(AS_FUNCTION(task->target));
            push(OBJ_VAL(closure));
            int argCount = 0;
            if (IS_LIST(task->args)) {
                ObjList* l = AS_LIST(task->args);
                for (int i = 0; i < l->items.count; i++) {
                    push(l->items.values[i]);
                    argCount++;
                }
            }
            vmCall(closure, argCount);
            if (run() != INTERPRET_OK) {
                /* GFI-09: mirror callRudyFunction's native-boundary raise
                 * contract. When the coroutine raises past this frame,
                 * raiseException() has already rewound vm.stackTop into the
                 * enclosing try handler - the pushed closure and arguments
                 * above handler->stackTop are gone. Popping here would
                 * consume the exception instance (or read below vm.stack
                 * after an unhandled raise's resetStack). Leave the stack
                 * to the handler machinery; the task deliberately stays
                 * not-done so a later gather() re-drive is observable. */
                return NONE_VAL;
            }
            task->result = pop();
            task->isDone = true;
            return task->result;
        }
        return NONE_VAL;
    } else if (IS_CLOSURE(target) || IS_FUNCTION(target)) {
        ObjClosure* closure = IS_CLOSURE(target) ? AS_CLOSURE(target) : newClosure(AS_FUNCTION(target));
        push(OBJ_VAL(closure));
        int argCount = 0;
        if (argc >= 2 && IS_LIST(args[1])) {
            ObjList* l = AS_LIST(args[1]);
            for (int i = 0; i < l->items.count; i++) {
                push(l->items.values[i]);
                argCount++;
            }
        }
        vmCall(closure, argCount);
        if (run() != INTERPRET_OK) {
            /* GFI-09: same native-boundary raise contract as the task
             * branch above - the unwind already restored the operand
             * stack into the handler, so returning without popping is
             * the only safe move. */
            return NONE_VAL;
        }
        return pop();
    }
    return target;
}

static Value asyncioGatherNative(int argc, Value* args) {
    ObjList* resultList = newList();
    push(OBJ_VAL(resultList));

    for (int i = 0; i < argc; i++) {
        Value item = args[i];
        if (IS_TASK(item)) {
            ObjTask* task = AS_TASK(item);
            if (!task->isDone && (IS_CLOSURE(task->target) || IS_FUNCTION(task->target))) {
                ObjClosure* closure = IS_CLOSURE(task->target) ? AS_CLOSURE(task->target) : newClosure(AS_FUNCTION(task->target));
                push(OBJ_VAL(closure));
                int argCount = 0;
                if (IS_LIST(task->args)) {
                    ObjList* l = AS_LIST(task->args);
                    for (int j = 0; j < l->items.count; j++) {
                        push(l->items.values[j]);
                        argCount++;
                    }
                }
                vmCall(closure, argCount);
                if (run() != INTERPRET_OK) {
                    /* GFI-09: the raise unwound the operand stack into the
                     * caller's try handler, wiping the anchored resultList
                     * above handler->stackTop. Bail without popping - the
                     * loop's early return also skips the final anchor pop,
                     * the same discipline builtinSorted() follows. */
                    return NONE_VAL;
                }
                task->result = pop();
                task->isDone = true;
            }
            listAppend(resultList, task->result);
        } else if (IS_CLOSURE(item) || IS_FUNCTION(item)) {
            ObjClosure* closure = IS_CLOSURE(item) ? AS_CLOSURE(item) : newClosure(AS_FUNCTION(item));
            push(OBJ_VAL(closure));
            vmCall(closure, 0);
            if (run() != INTERPRET_OK) {
                /* GFI-09: identical raise contract - never pop after the
                 * unwind. Returning NONE_VAL here skips both the row
                 * append and the anchored resultList pop below. */
                return NONE_VAL;
            }
            listAppend(resultList, pop());
        } else {
            listAppend(resultList, item);
        }
    }

    pop(); // resultList
    return OBJ_VAL(resultList);
}

// ==========================================
// 15. Lock-Free Isolated Actor Model Module
// ==========================================

static int nextActorId = 1;

static Value actorSpawnNative(int argc, Value* args) {
    if (argc < 1) {
        runtimeError("actor.spawn(fn, [args]) requires target function.");
        return NONE_VAL;
    }
    Value target = args[0];
    Value aargs = (argc >= 2) ? args[1] : OBJ_VAL(newList());
    ObjActor* actor = newActor(nextActorId++, target, aargs);
    actor->isRunning = true;
    return OBJ_VAL(actor);
}

static Value actorSendNative(int argc, Value* args) {
    if (argc < 2 || !IS_ACTOR(args[0])) {
        runtimeError("actor.send(actor, msg) requires actor and message.");
        return NONE_VAL;
    }
    ObjActor* actor = AS_ACTOR(args[0]);
    writeValueArray(&actor->inbox, args[1]);
    return BOOL_VAL(true);
}

static Value actorRecvNative(int argc, Value* args) {
    if (argc < 1 || !IS_ACTOR(args[0])) {
        runtimeError("actor.recv(actor) requires actor instance.");
        return NONE_VAL;
    }
    ObjActor* actor = AS_ACTOR(args[0]);
    if (actor->head >= actor->inbox.count) {
        return NONE_VAL;
    }
    Value msg = actor->inbox.values[actor->head++];
    if (actor->head >= actor->inbox.count) {
        actor->head = 0;
        actor->inbox.count = 0;
    }
    return msg;
}

static Value actorSelfNative(int argc, Value* args) {
    (void)argc; (void)args;
    return INT_VAL(1);
}

static Value actorIsAliveNative(int argc, Value* args) {
    if (argc < 1 || !IS_ACTOR(args[0])) return BOOL_VAL(false);
    return BOOL_VAL(AS_ACTOR(args[0])->isRunning);
}

static Value actorChannelNative(int argc, Value* args) {
    int capacity = 0;
    if (argc >= 1 && IS_INT(args[0])) {
        capacity = (int)AS_INT(args[0]);
    }
    return OBJ_VAL(newChannel(capacity));
}

static Value actorPoolNative(int argc, Value* args) {
    if (argc < 2) {
        runtimeError("actor.Pool(size, worker_fn) requires size and worker function.");
        return NONE_VAL;
    }
    int size = 1;
    if (IS_INT(args[0])) {
        size = (int)AS_INT(args[0]);
    }
    Value workerFn = args[1];
    return OBJ_VAL(newActorPool(size, workerFn));
}

static Value actorSupervisorNative(int argc, Value* args) {
    ObjString* strategy = copyString("one_for_one", 11);
    if (argc >= 1 && IS_STRING(args[0])) {
        strategy = AS_STRING(args[0]);
    }
    return OBJ_VAL(newSupervisor(strategy));
}

static Value actorRingBufferNative(int argc, Value* args) {
    int capacity = 16;
    if (argc >= 1 && IS_INT(args[0])) {
        capacity = (int)AS_INT(args[0]);
    }
    return OBJ_VAL(newRingBuffer(capacity));
}

Value dataframeDataFrameNative(int argc, Value* args) {
    if (argc < 1 || !IS_DICT(args[0])) {
        runtimeError("dataframe.DataFrame(dict) requires a dictionary of columns.");
        return NONE_VAL;
    }
    ObjDict* dict = AS_DICT(args[0]);
    int numCols = dict->count;
    int numRows = 0;
    ObjString** colNames = ALLOCATE(ObjString*, numCols > 0 ? numCols : 1);
    ValueArray* columns = ALLOCATE(ValueArray, numCols > 0 ? numCols : 1);

    int c = 0;
    for (int i = 0; i < dict->capacity; i++) {
        if (dict->entries[i].isOccupied && !dict->entries[i].isTombstone) {
            Value keyVal = dict->entries[i].key;
            Value val = dict->entries[i].value;
            if (IS_STRING(keyVal)) {
                colNames[c] = AS_STRING(keyVal);
                initValueArray(&columns[c]);
                if (IS_LIST(val)) {
                    ObjList* list = AS_LIST(val);
                    if (c == 0 || list->items.count > numRows) {
                        numRows = list->items.count;
                    }
                    for (int j = 0; j < list->items.count; j++) {
                        writeValueArray(&columns[c], list->items.values[j]);
                    }
                } else {
                    writeValueArray(&columns[c], val);
                    if (numRows == 0) numRows = 1;
                }
                c++;
            }
        }
    }
    return OBJ_VAL(newDataFrame(numRows, numCols, colNames, columns));
}

Value callRudyFunction(Value target, int argc, Value* args) {
    if (IS_CLOSURE(target) || IS_FUNCTION(target)) {
        ObjClosure* closure = IS_CLOSURE(target) ? AS_CLOSURE(target) : newClosure(AS_FUNCTION(target));
        push(OBJ_VAL(closure));
        for (int i = 0; i < argc; i++) {
            push(args[i]);
        }
        vmCall(closure, argc);
        /* GFI-08: mirror vmInvokeCallable's native-boundary contract. When
         * the callee raises past this frame, run() stops at its loop top
         * with exceptionRaised set, and raiseException() has already
         * rewound vm.stackTop into the enclosing try handler - the pushed
         * closure and arguments above handler->stackTop are gone. Popping
         * here would consume the exception instance (or read below
         * vm.stack after an unhandled raise's resetStack) and shift the
         * caller's operand stack: the corruption behind the sorted(key=)
         * teardown segfault. Leave the stack to the handler machinery. */
        if (run() != INTERPRET_OK) {
            return NONE_VAL;
        }
        return pop();
    } else if (IS_NATIVE(target)) {
        ObjNative* native = AS_NATIVE(target);
        return native->function(argc, args);
    }
    return NONE_VAL;
}


void registerBuiltinConcurrency(void) {
    // Global debugger entry point (Python parity); the implementation lives above.
    defineNativeInTable(&vm.globals, "breakpoint", builtinBreakpoint, 0);

    ObjModule* mpMod = getOrCreateModule("multiprocessing");
    defineNativeInTable(&mpMod->globals, "Process", threadingThreadNative, -1);
    defineNativeInTable(&mpMod->globals, "Lock", threadingLockNative, 0);

    ObjModule* threadMod = getOrCreateModule("threading");
    defineNativeInTable(&threadMod->globals, "Thread", threadingThreadNative, -1);
    defineNativeInTable(&threadMod->globals, "Lock", threadingLockNative, 0);

    ObjModule* asyncMod = getOrCreateModule("asyncio");
    defineNativeInTable(&asyncMod->globals, "sleep", asyncioSleepNative, 1);
    defineNativeInTable(&asyncMod->globals, "create_task", asyncioCreateTaskNative, -1);
    defineNativeInTable(&asyncMod->globals, "run", asyncioRunNative, -1);
    defineNativeInTable(&asyncMod->globals, "gather", asyncioGatherNative, -1);

    ObjModule* actorMod = getOrCreateModule("actor");
    defineNativeInTable(&actorMod->globals, "spawn", actorSpawnNative, -1);
    defineNativeInTable(&actorMod->globals, "send", actorSendNative, 2);
    defineNativeInTable(&actorMod->globals, "recv", actorRecvNative, -1);
    defineNativeInTable(&actorMod->globals, "self", actorSelfNative, 0);
    defineNativeInTable(&actorMod->globals, "is_alive", actorIsAliveNative, 1);
    defineNativeInTable(&actorMod->globals, "Channel", actorChannelNative, -1);
    defineNativeInTable(&actorMod->globals, "channel", actorChannelNative, -1);
    defineNativeInTable(&actorMod->globals, "Pool", actorPoolNative, 2);
    defineNativeInTable(&actorMod->globals, "pool", actorPoolNative, 2);
    defineNativeInTable(&actorMod->globals, "Supervisor", actorSupervisorNative, -1);
    defineNativeInTable(&actorMod->globals, "supervisor", actorSupervisorNative, -1);
    defineNativeInTable(&actorMod->globals, "RingBuffer", actorRingBufferNative, -1);
    defineNativeInTable(&actorMod->globals, "ring_buffer", actorRingBufferNative, -1);
}
