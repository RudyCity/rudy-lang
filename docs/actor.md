# Rudy Actors — Cooperative Message-Passing Concurrency

Rudy provides a simple actor model for **cooperative, message-passing
concurrency**. The implementation is in `src/builtin.c` (the native
dispatch table) and `include/rudy/object.h` (the `ObjActor` struct).

> **Authority:** This file documents the behavior implemented in
> `src/builtin.c` and the types declared in `include/rudy/object.h`.
> When the source disagrees with this file, this file wins — open a
> `docs:` PR to fix the source.

## What Rudy calls an "actor"

An actor is a **routable, message-handling, in-process green thread**.
The header is:

```c
typedef struct ObjActor {
    Obj obj;             // GC header
    int id;              // monotonically increasing; assigned at spawn
    Value target;        // the function to run on each receive
    ValueArray inbox;    // queued messages (FIFO)
    ValueArray args;     // arguments passed to `target` at spawn
    bool isRunning;
} ObjActor;
```

Each actor has:

* A **unique integer id** (assigned at spawn; never reused).
* A **target function** (the message handler).
* A **mailbox** (FIFO of pending messages).
* An **arg list** for the initial run.

## Module API

```python
import actor

def handler(msg):
    print(f"actor got: {msg}")
    return msg

a = actor.spawn(handler)              # returns an ObjActor
actor.send(a, "hello")                # enqueue a message
actor.send(a, 42)                     # any Value is a valid message
got = actor.recv(a)                   # dequeue (returns None if empty)
alive = actor.is_alive(a)             # bool
print(a.id)                          # 1, 2, 3, ...
```

## Cooperative scheduling

Rudy actors are **cooperative, not pre-emptive**. An actor only runs
when the script explicitly calls a "pump" function (`actor.recv` with
a non-empty inbox, or `actor.run`/`actor.tick` if those are exposed).
This is intentional: it means the user is never surprised by a
context switch in the middle of a C function call, and there are no
race conditions on shared C state.

The runtime does **not** spin up OS threads for actors. The
cooperative model is single-threaded; the user is responsible for
arranging the pumping.

> **Asyncio interop.** Actors can be combined with
> `asyncio.create_task` and friends. The example
> `examples/28_actor_model_concurrency.rdy` shows the standard
> pattern of one asyncio task per actor that pumps its mailbox.

## Message ordering

* `actor.send(a, msg)` appends to `a.inbox` (FIFO).
* `actor.recv(a)` removes and returns the **head** of `a.inbox`. If
  the inbox is empty, it returns `None`.
* The implementation does a `memmove`-style shift of the underlying
  `ValueArray` on every recv — **O(n)** per recv. This is fine for
  small mailboxes but is not a good fit for an actor that processes
  millions of messages.

## Lifecycle

| State transition          | Trigger                               |
|---------------------------|---------------------------------------|
| (no state) → alive        | `actor.spawn(handler, [args])`        |
| alive → alive             | `actor.send` / `actor.recv`           |
| alive → dead              | `actor.kill(a)` (if exposed), or when the actor's handler returns a sentinel like `actor.EXIT` |
| dead                      | `actor.is_alive(a)` returns `false`   |
| dead → GC'd               | when the actor object is no longer reachable |

There is no formal "exit" message. The convention in the examples is
for the handler to return a special sentinel or raise a
`SystemExit`-like exception.

## Memory model

* The actor object itself is a **regular GC-managed Obj**. It
  follows the normal `Obj*` lifecycle: reachable from the VM stack,
  globals, or another object's upvalues → not collected.
* The **mailbox** is a `ValueArray` (a growable C array of `Value`).
  The `Value`s inside are **GC-tracked**: if a message contains
  references to other `Obj*`, those references are scanned during
  GC marking.
* The **target function** is a `Value` pointing to an `ObjClosure`
  or an `ObjFunction`. Marked accordingly.

## Limitations

* **No backpressure.** A sender can fill the mailbox arbitrarily
  large. The mailbox grows by `ValueArray` growth (doubling
  strategy); there is no high-water mark.
* **No priorities.** All messages are FIFO. A "later but more
  important" message waits its turn.
* **No remote actors.** All actors live in the same process. There
  is no "actor at host:port". Distributed actors are a roadmap
  item.
* **No supervision tree.** An actor that throws an exception
  propagates it to the runtime; there is no parent-actor restart
  semantics.
* **No selective receive.** There is no way to "wait for a message
  matching pattern P". You can only recv the head or nothing.

## Debugging

If an actor is "stuck" (not consuming messages), the most common
causes are:

1. **No one is calling `actor.recv(a)`.** The actor's handler is
   only invoked when the script pumps the mailbox. If the script
   stops pumping, messages accumulate.
2. **The handler raised.** Check the runtime error output; an
   unhandled exception in an actor's handler is fatal to the
   process (unless the script catches it).
3. **Deadlock from synchronous send.** There is no synchronous
   "send-and-wait" in the current API. If you find yourself waiting
   for a reply, design the protocol as two actors (or use
   `asyncio.Future` semantics).

## See also

* `src/builtin.c:2300-2370` — the actor module's C implementation.
* `include/rudy/object.h:ObjActor` — the struct.
* `examples/28_actor_model_concurrency.rdy` — a working example
  with two actors exchanging messages.
* `docs/profiler.md` — actor-related sections in the profile output.
* `docs/gc.md` — actor objects are GC-managed.
