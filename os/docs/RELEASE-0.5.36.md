# RudyOS 0.5.36 — /dev/random and /dev/urandom

Released 2026-12-08. Pseudo-random device nodes.

## What is new

* `/dev/random` and `/dev/urandom` map to `FD_DEV` idx 3. Reads return up to
  256 bytes from an xorshift32 generator seeded with a fixed constant; writes are
  discarded. Both appear in `/dev` and report `S_IFCHR` 0666.
* Demo extends the device check with `head -c 8 /dev/urandom | wc -c; echo
  urandom-ok`.

## Verified

```
demo        : dev nodes exit=0
devdir-ok
devnull-ok
urandom-ok
```

`bash os/tools/e2e-linux.sh` (WSL QEMU 8.2, TCG) →
**PASS 181 / SKIP 0 / FAIL 0**; kernel.bin = **425,068 B** (831 sectors,
padded to 425,472).

## Limits

* Not cryptographic: single xorshift32 state seeded with a constant, shared
  globally, capped at 256 bytes per read; no entropy pool or blocking behaviour.
* Both names behave identically (urandom semantics).
