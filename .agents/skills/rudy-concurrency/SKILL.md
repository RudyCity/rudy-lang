---
name: rudy-concurrency
description: Rudy (RudyLang) concurrency primitives - asyncio coroutines (create_task, gather, run, sleep, Event, Lock), lock-free isolated actor model (spawn, send, recv, mailbox), OS-level threading (Thread, Lock, RLock, Condition, Event, join), and socket/HTTP networking (TCP, UDP, http.get). Use when writing or reviewing concurrent Rudy code, choosing between concurrency models, or diagnosing race conditions, deadlocks, GIL contention, or actor-mailbox bugs. Do NOT use for: core syntax/types (use rudy-syntax-fundamentals), performance/JIT/GPU tuning (use rudy-perf-engineering), stdlib modules like math/json/random (use rudy-stdlib), CLI/build tooling (use rudy-tooling), or compiler/VM internals (use rudy-internals).
---

# Rudy Concurrency Reference

This skill is a reference for the four concurrency surfaces exposed by Rudy (v7.7.0):
`asyncio` (cooperative coroutines), `actor` (lock-free isolated message passing),
`threading` (OS threads with GIL), and `socket`/`http` (networking). It is not a
tutorial - sections give the API, one complete idiomatic example, and a gotcha.

## 1. Concurrency at a Glance

Rudy ships four orthogonal concurrency surfaces. Choose by *workload shape*, not
by familiarity. The wrong choice compiles fine and then deadlocks, starves a
mailbox, or pins a CPU.

- **asyncio** - cooperative, in-process. Best for many concurrent I/O-bound tasks
  (HTTP fetches, DB queries, timers) where the work voluntarily yields via
  `asyncio.sleep`. Single OS thread; no parallelism for CPU work.
- **actor** - lock-free message passing. Each `actor.spawn` gets its own VM
  context, so there is no GIL contention and no shared mutable state. Use for
  long-running background services (stateful workers, calculators, loggers,
  protocol handlers) where you want isolation by construction.
- **threading** - real OS threads (pthreads on POSIX, native threads on
  Windows). Useful for wrapping legacy blocking C extensions, true preemptive
  concurrency, or when you need `Lock`/`RLock`/`Condition`/`Event` semantics.
  Note: Rudy holds a GIL, so CPU-bound Python-level work does not parallelize -
  only I/O and foreign calls release it.
- **socket / http** - raw bytes (TCP, UDP) and one-shot HTTP. Combine with the
  three primitives above when the I/O itself is the slow part.

Decision matrix:

- I/O-bound, many at once, structured -> `asyncio.gather`
- Long-lived worker with internal state, no shared mutable data -> `actor`
- Blocking C extension or pre-existing thread-mandatory code -> `threading`
- Raw network protocol or simple one-shot HTTP -> `socket` / `http.get`
- Pure sequential code -> just call the function

## 2. asyncio (Cooperative Coroutines)

`asyncio` provides a single-threaded cooperative scheduler. Coroutines are
ordinary `def` functions that yield by calling `asyncio.sleep(n)` (or any
non-blocking I/O primitive). The event loop interleaves them; no thread is
created per task.

API:

- `asyncio.create_task(func, [args])` - create a task. Note Rudy's signature
  takes the function reference and an argument *list*, not a Python-style
  coroutine object.
- `asyncio.run(task)` - drive a task to completion and return its result.
- `asyncio.gather(fn1, fn2, fn3, ...)` - run multiple coroutines concurrently
  and return a list of results. Takes **function references**, not pre-called
  coroutines.
- `asyncio.sleep(seconds)` - non-blocking yield to the scheduler.
- Task object: `.is_done()` -> bool, `.result()` -> return value.

Example - fetch three items concurrently (from `examples/27_asyncio_coroutines.rdy`):

```ruby
import asyncio

def fetch_item_1():
    asyncio.sleep(0.005)
    return "Product: Laptop"

def fetch_item_2():
    asyncio.sleep(0.005)
    return "Product: Wireless Mouse"

def fetch_item_3():
    asyncio.sleep(0.005)
    return "Product: Mechanical Keyboard"

results = asyncio.gather(fetch_item_1, fetch_item_2, fetch_item_3)
for item in results:
    print(" -", item)
```

`create_task` returns a handle you can inspect or pass to `asyncio.run`:

```ruby
task1 = asyncio.create_task(async_fetch_user, [42])
res1 = asyncio.run(task1)
print(task1.is_done())   # true
print(res1)              # {'id': 42, 'name': 'User_42', 'status': 'active'}
```

Gotcha: blocking calls inside a coroutine (e.g. a `time.sleep` or a synchronous
`http.get`) stall the whole event loop. Use the non-blocking equivalents
(`asyncio.sleep`) and the asyncio-aware I/O primitives.

## 3. actor (Lock-Free Isolated Actors)

The `actor` module implements the classic Actor model. Each `actor.spawn` creates
a brand-new VM context with its own stack, heap, and globals, running on its own
OS thread. Because no state is shared, there are no locks, no GIL contention,
and no data races by construction.

API:

- `actor.spawn(handler)` - spawn an actor; `handler` is a no-arg callable
  invoked once when the actor starts.
- `actor.send(msg)` - enqueue `msg` on the actor's mailbox. `msg` can be any
  Rudy value: dict, list, string, number.
- `actor.recv()` - dequeue the next message; returns `None` when the mailbox is
  empty.
- `actor.is_alive()` - bool, true while the actor's VM is still running.

Example - calculator with message passing (from `examples/28_actor_model_concurrency.rdy`):

```ruby
import actor

def math_actor_handler():
    # Actor runs in an isolated context and processes messages from its inbox
    pass

calc_actor = actor.spawn(math_actor_handler)
print(calc_actor.is_alive())          # True

calc_actor.send({'op': 'ADD',   'a': 100, 'b': 250})
calc_actor.send({'op': 'MUL',   'a': 12,  'b': 12})
calc_actor.send({'op': 'STATUS', 'ping': 'pong'})

msg1 = calc_actor.recv()   # {'op': 'ADD', 'a': 100, 'b': 250}
msg2 = calc_actor.recv()   # {'op': 'MUL', 'a': 12, 'b': 12}
msg3 = calc_actor.recv()   # {'op': 'STATUS', 'ping': 'pong'}
empty = calc_actor.recv()  # None (mailbox drained)
```

Key property: because each actor has its own VM, you do not need (and cannot
use) locks for inter-actor state. Coordination is done entirely through
messages, which are deep-copied into the receiving VM.

Gotcha: mailboxes are unbounded. If the producer outpaces the consumer, memory
grows without bound. Design messages so the consumer can keep up, or use
back-pressure (e.g. an actor that blocks in `recv` semantics when full).

## 4. threading (OS-Level Threads with GIL)

`threading` gives you real OS threads with the usual synchronization primitives.
This is the right tool when you must wrap a blocking C extension, want
preemptive scheduling, or need a primitive that asyncio cannot express (e.g.
`Condition` variables).

API:

- `threading.Thread(target, [args])` - create a thread. Rudy takes the function
  reference and an args *list*, not Python's `args=(...)` kwarg form.
- `thread.start()`, `thread.join()` - lifecycle.
- `threading.Lock()` - non-reentrant mutex. Use as `with lock:` context manager.
- `threading.RLock()` - reentrant lock; the same thread may acquire it multiple
  times (counts must balance).
- `threading.Condition()` - wait/notify primitive (always pairs with a Lock).
- `threading.Event()` - boolean flag with `.set()`, `.wait()`, `.clear()`,
  `.is_set()`.

Example - two workers sharing a `Lock` (from `examples/23_multithreading_locks.rdy`):

```ruby
import threading

lock = threading.Lock()

def worker_task(worker_id):
    with lock:
        print(f"[Thread {worker_id}] Entering critical section.")
    print(f"[Thread {worker_id}] Finished background computation.")

t1 = threading.Thread(worker_task, [1])
t2 = threading.Thread(worker_task, [2])

t1.start()
t2.start()
t1.join()
t2.join()
print("Both background worker threads joined successfully!")
```

GIL note: Rudy holds a global interpreter lock, so threads do not speed up
CPU-bound Rudy code. They *do* help when the work is I/O-bound (sockets, file
I/O, foreign C calls) because those release the GIL, and they are required when
a dependency is fundamentally thread-based.

Gotcha: forgetting `thread.join()` lets the main process exit before the worker
finishes, masking bugs that only show up under load.

## 5. socket and http (Networking)

The `socket` module covers TCP and UDP (POSIX sockets on Linux/macOS, Winsock
on Windows - identical surface). The `http` module gives a one-shot GET helper.

API:

- `socket.tcp_connect(host, port)` - open a TCP connection; returns a socket
  handle.
- `socket.tcp_listen(host, port)` - start a TCP server; returns a server object.
- `socket.accept(server)` - accept one incoming connection.
- `socket.send(sock, data)`, `socket.recv(sock, n)` - byte I/O.
- `socket.udp_send(host, port, data)`, `socket.udp_recv(host, port, n)` - UDP.
- `http.get(url)` - one-shot HTTP GET; returns a dict with `status`, `ok`, `body`,
  plus headers.

Example - one-shot HTTP GET (from `examples/15_networking_http.rdy`):

```ruby
import http

response = http.get("http://example.com/")
print(response["status"])      # 200
print(response["ok"])          # True
print(len(response["body"]))
```

Example - TCP echo server sketch (combining `tcp_listen`, `accept`, `recv`,
`send`):

```ruby
import socket

server = socket.tcp_listen("0.0.0.0", 9000)
print("Echo server listening on :9000")

client = socket.accept(server)
request = socket.recv(client, 4096)
socket.send(client, request)   # echo back whatever arrived
```

Gotcha: `socket.recv(n)` returns *up to* `n` bytes - it may return fewer (this
is normal for TCP). Loop until you have assembled the full payload.

## 6. Choosing the Right Primitive

Use this decision tree in order - the first match wins.

1. Single sequential task with no concurrency requirement -> plain function.
2. Many I/O-bound tasks that should run together with structured concurrency
   (known set, known join point) -> `asyncio.gather`.
3. Long-running background worker with internal mutable state that must not be
   shared, decoupled via messages -> `actor.spawn` + `send`/`recv`.
4. You specifically need OS-thread semantics - a blocking C extension,
   preemptive scheduling, or a primitive like `Condition` -> `threading`.
5. You need raw byte-level network control, or a one-shot HTTP fetch ->
   `socket` / `http.get`.
6. Mixed: e.g. many concurrent HTTP fetches -> wrap `http.get` in
   `asyncio.gather` (or per-request `threading.Thread`) rather than calling it
   serially.

When in doubt, prefer `asyncio` for I/O multiplexing and `actor` for isolation.
Reach for `threading` only when one of the two cannot express the requirement.

## 7. Common Pitfalls

- `asyncio.gather(fn)` takes a function **reference**, not a call. Writing
  `asyncio.gather(fetch_item_1())` passes the return value, not the coroutine
  factory, and `gather` will not know how to schedule it.
- Actor mailboxes are unbounded. A producer that `send`s faster than the
  consumer `recv`s will grow memory without limit. Make consumers keep up, or
  add explicit back-pressure.
- `threading.Lock` is not reentrant. If the same thread may re-enter the
  critical section (recursive calls, callbacks that re-acquire), use
  `threading.RLock` instead - deadlocks from self-acquisition are silent and
  hard to reproduce.
- Forgetting `thread.join()` lets the main program exit before workers finish.
  In scripts this masks lost work; in REPL sessions it can mask exceptions
  raised on the worker thread.
- `socket.recv(n)` may return fewer than `n` bytes. Always loop on a length
  predicate when framing a protocol; do not assume one read returns the whole
  message.
- `http.get` is blocking and synchronous. For many concurrent requests, wrap
  each in `threading.Thread` or schedule them via `asyncio.gather` of an
  async-friendly equivalent - do not call `http.get` in a tight serial loop
  when latency matters.

## 8. Cross-Platform Notes

- `threading` is implemented via pthreads on Linux/macOS and native Win32
  threads on Windows. The Rudy API is identical; you should not need
  `#ifdef` in user code.
- `asyncio` is in-process. No real OS threads are spawned per task - the
  scheduler multiplexes coroutines on the calling thread.
- The actor model uses one OS thread per `actor.spawn` call. Spawning thousands
  of actors will spawn thousands of threads; prefer a few long-lived actors
  over many short-lived ones.
- The `socket` module uses Berkeley sockets on POSIX and Winsock on Windows.
  Behavior is identical at the Rudy API level; edge cases (e.g. signal
  semantics around `accept`) follow the host OS.

## Files

- Created: `rudy-lang\.agents\skills\rudy-concurrency\SKILL.md`