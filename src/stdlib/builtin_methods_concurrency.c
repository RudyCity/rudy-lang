#include "rudy/stdlib/builtin_internal.h"

bool callConcurrencyMethod(Value receiver, const char* methodName, int argCount, Value* args, Value* outResult) {
    if (IS_THREAD(receiver)) {
        ObjThread* t = AS_THREAD(receiver);

        if (strcmp(methodName, "start") == 0) {
            // B3 fix: launch a real OS thread instead of just setting isAlive=true
            if (t->isAlive) {
                *outResult = NONE_VAL; // already running, no-op
                return true;
            }
#ifdef _WIN32
            // Release GIL so the worker thread can acquire it when it runs
            LeaveCriticalSection(VM_GIL);
            HANDLE h = CreateThread(NULL, 0, threadWorkerWin32, t, 0, NULL);
            // Re-acquire GIL for the main thread to continue
            EnterCriticalSection(VM_GIL);
            if (h != NULL) {
                t->handle = (void*)h;
                t->isAlive = true;
            } else {
                runtimeError("threading: CreateThread failed (error %lu).", GetLastError());
                return false;
            }
#elif defined(__linux__) || defined(__APPLE__)
            t->isAlive = true;
#else
            t->isAlive = true;
#endif
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "join") == 0) {
            // B3 fix: release GIL so worker can run, then wait, then reacquire
#ifdef _WIN32
            if (t->handle != NULL) {
                LeaveCriticalSection(VM_GIL);   // let worker run
                WaitForSingleObject((HANDLE)t->handle, INFINITE);
                EnterCriticalSection(VM_GIL);   // worker is done, reacquire
                CloseHandle((HANDLE)t->handle);
                t->handle = NULL;
            }
#endif
            t->isAlive = false;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "is_alive") == 0) {
#ifdef _WIN32
            if (t->handle != NULL) {
                DWORD exitCode = STILL_ACTIVE;
                GetExitCodeThread((HANDLE)t->handle, &exitCode);
                t->isAlive = (exitCode == STILL_ACTIVE);
            }
#endif
            *outResult = BOOL_VAL(t->isAlive);
            return true;
        }
    }

    // 8. Lock Methods
    if (IS_LOCK(receiver)) {
        ObjLock* lock = AS_LOCK(receiver);

        if (strcmp(methodName, "acquire") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) {
                EnterCriticalSection((CRITICAL_SECTION*)lock->mutex);
            }
#endif
            lock->isLocked = true;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "release") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) {
                LeaveCriticalSection((CRITICAL_SECTION*)lock->mutex);
            }
#endif
            lock->isLocked = false;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "__enter__") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) EnterCriticalSection((CRITICAL_SECTION*)lock->mutex);
#endif
            lock->isLocked = true;
            *outResult = receiver;
            return true;
        }

        if (strcmp(methodName, "__exit__") == 0) {
#ifdef _WIN32
            if (lock->mutex != NULL) LeaveCriticalSection((CRITICAL_SECTION*)lock->mutex);
#endif
            lock->isLocked = false;
            *outResult = NONE_VAL;
            return true;
        }
    }

    // 9. Actor Methods
    if (IS_ACTOR(receiver)) {
        ObjActor* actor = AS_ACTOR(receiver);

        if (strcmp(methodName, "send") == 0) {
            if (argCount < 1) {
                runtimeError("actor.send(msg) requires 1 argument.");
                return false;
            }
            writeValueArray(&actor->inbox, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "recv") == 0) {
            if (actor->inbox.count == 0) {
                *outResult = NONE_VAL;
                return true;
            }
            Value msg = actor->inbox.values[0];
            for (int i = 0; i < actor->inbox.count - 1; i++) {
                actor->inbox.values[i] = actor->inbox.values[i + 1];
            }
            actor->inbox.count--;
            *outResult = msg;
            return true;
        }

        if (strcmp(methodName, "is_alive") == 0) {
            *outResult = BOOL_VAL(actor->isRunning);
            return true;
        }
    }

    // 10. Task Methods (AsyncIO)
    if (IS_TASK(receiver)) {
        ObjTask* task = AS_TASK(receiver);

        if (strcmp(methodName, "result") == 0) {
            *outResult = task->result;
            return true;
        }

        if (strcmp(methodName, "is_done") == 0) {
            *outResult = BOOL_VAL(task->isDone);
            return true;
        }
    }

    // 11. Channel Methods
    if (IS_CHANNEL(receiver)) {
        ObjChannel* chan = AS_CHANNEL(receiver);

        if (strcmp(methodName, "send") == 0) {
            if (argCount < 1) {
                runtimeError("channel.send(msg) requires 1 argument.");
                return false;
            }
            if (chan->isClosed) {
                runtimeError("Cannot send to a closed channel.");
                return false;
            }
            if (chan->capacity > 0 && chan->items.count >= chan->capacity) {
                *outResult = BOOL_VAL(false);
                return true;
            }
            writeValueArray(&chan->items, args[0]);
            gcWriteBarrier((Obj*)chan, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "recv") == 0) {
            if (chan->items.count == 0) {
                *outResult = NONE_VAL;
                return true;
            }
            Value msg = chan->items.values[0];
            for (int i = 0; i < chan->items.count - 1; i++) {
                chan->items.values[i] = chan->items.values[i + 1];
            }
            chan->items.count--;
            *outResult = msg;
            return true;
        }

        if (strcmp(methodName, "close") == 0) {
            chan->isClosed = true;
            *outResult = NONE_VAL;
            return true;
        }

        if (strcmp(methodName, "is_closed") == 0) {
            *outResult = BOOL_VAL(chan->isClosed);
            return true;
        }

        if (strcmp(methodName, "is_empty") == 0) {
            *outResult = BOOL_VAL(chan->items.count == 0);
            return true;
        }

        if (strcmp(methodName, "is_full") == 0) {
            *outResult = BOOL_VAL(chan->capacity > 0 && chan->items.count >= chan->capacity);
            return true;
        }

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(chan->items.count);
            return true;
        }
    }

    // 12. ActorPool Methods
    if (IS_ACTOR_POOL(receiver)) {
        ObjActorPool* pool = AS_ACTOR_POOL(receiver);

        if (strcmp(methodName, "map") == 0) {
            if (argCount < 1 || !IS_LIST(args[0])) {
                runtimeError("pool.map(items) requires a list of items.");
                return false;
            }
            ObjList* inList = AS_LIST(args[0]);
            ObjList* outList = newList();
            push(OBJ_VAL(outList));
            for (int i = 0; i < inList->items.count; i++) {
                Value item = inList->items.values[i];
                Value res = callRudyFunction(pool->workerFn, 1, &item);
                listAppend(outList, res);
            }
            *outResult = pop();
            return true;
        }

        if (strcmp(methodName, "submit") == 0 || strcmp(methodName, "apply") == 0) {
            if (argCount < 1) {
                runtimeError("pool.submit(item) requires an argument.");
                return false;
            }
            *outResult = callRudyFunction(pool->workerFn, argCount, args);
            return true;
        }

        if (strcmp(methodName, "size") == 0) {
            *outResult = INT_VAL(pool->size);
            return true;
        }

        if (strcmp(methodName, "shutdown") == 0) {
            pool->isClosed = true;
            *outResult = NONE_VAL;
            return true;
        }
    }

    // 13. Supervisor Methods
    if (IS_SUPERVISOR(receiver)) {
        ObjSupervisor* sup = AS_SUPERVISOR(receiver);

        if (strcmp(methodName, "supervise") == 0) {
            if (argCount < 1) {
                runtimeError("supervisor.supervise(actor) requires an actor.");
                return false;
            }
            writeValueArray(&sup->supervisedActors, args[0]);
            writeValueArray(&sup->restartCounts, INT_VAL(0));
            gcWriteBarrier((Obj*)sup, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "supervised_count") == 0) {
            *outResult = INT_VAL(sup->supervisedActors.count);
            return true;
        }

        if (strcmp(methodName, "strategy") == 0) {
            *outResult = OBJ_VAL(sup->strategy);
            return true;
        }

        if (strcmp(methodName, "restart_all") == 0) {
            for (int i = 0; i < sup->restartCounts.count; i++) {
                sup->restartCounts.values[i] = INT_VAL(AS_INT(sup->restartCounts.values[i]) + 1);
            }
            *outResult = INT_VAL(sup->supervisedActors.count);
            return true;
        }
    }

    // 14. RingBuffer Methods
    if (IS_RING_BUFFER(receiver)) {
        ObjRingBuffer* rb = AS_RING_BUFFER(receiver);

        if (strcmp(methodName, "push") == 0) {
            if (argCount < 1) {
                runtimeError("ring_buffer.push(value) requires an argument.");
                return false;
            }
            if (rb->count >= rb->capacity) {
                *outResult = BOOL_VAL(false);
                return true;
            }
            rb->buffer[rb->head] = args[0];
            rb->head = (rb->head + 1) % rb->capacity;
            rb->count++;
            gcWriteBarrier((Obj*)rb, args[0]);
            *outResult = BOOL_VAL(true);
            return true;
        }

        if (strcmp(methodName, "pop") == 0) {
            if (rb->count == 0) {
                *outResult = NONE_VAL;
                return true;
            }
            Value val = rb->buffer[rb->tail];
            rb->buffer[rb->tail] = NONE_VAL;
            rb->tail = (rb->tail + 1) % rb->capacity;
            rb->count--;
            *outResult = val;
            return true;
        }

        if (strcmp(methodName, "is_empty") == 0) {
            *outResult = BOOL_VAL(rb->count == 0);
            return true;
        }

        if (strcmp(methodName, "is_full") == 0) {
            *outResult = BOOL_VAL(rb->count >= rb->capacity);
            return true;
        }

        if (strcmp(methodName, "count") == 0 || strcmp(methodName, "len") == 0) {
            *outResult = INT_VAL(rb->count);
            return true;
        }

        if (strcmp(methodName, "capacity") == 0) {
            *outResult = INT_VAL(rb->capacity);
            return true;
        }
    }


    return false;
}
