# RudyOS 0.5.27 — fork children inherit callee-saved registers

Released 2026-12-08. Kernel fix that makes generic C `fork` children safe.

## What is new

* `Task.user_regs[6]` holds `rbx`, `rbp`, `r12`–`r15` for a fork child.
* `syscall_fork_regs()` copies them from the parent's syscall frame, and a new
  `enter_user_regs()` in `os/kernel/user.S` loads them (plus `rax = 0`) before
  `iretq` into ring 3. `execve` still uses the old `enter_user3`.
* `os/user/shmfutex.c` now keeps the shared-frame pointer in a register across
  `fork` (no global workaround), so the passing demo is direct evidence of the
  fix.

## Verified

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 169 / SKIP 0 / FAIL 0**; kernel.bin = **410,532 B** (802 sectors,
padded to 410,624).

## Correction to 0.5.25 notes

The 8 failures seen when this fix was first attempted came from the then
unscoped **shared mmap registry**, not from register inheritance. Once the
registry was scoped by owner pid, the fix passes every existing busybox fork
path.

## Limits

Only the System V/AMD64 callee-saved set is inherited; caller-saved registers are
not defined across `fork` (as on Linux, they are unspecified).
