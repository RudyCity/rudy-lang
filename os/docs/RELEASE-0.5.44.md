# RudyOS 0.5.44 — H34 slice A: Alpine bzImage on disk + boot-protocol probe

Released 2026-12-09. First real step of the Linux-guest track: the Alpine
kernel and initramfs now live on the RudyOS image, and the kernel parses the
Linux boot-protocol header inside the hypervisor probe.

## What changed

* **build.sh** appends the Alpine assets to the image when present:
  `vmlinuz-lts` (10,961,920 B) at LBA 40960 and `initramfs-lts` (26,012,806 B)
  at LBA 65536; a generated `h34_image.h` carries the LBAs/sector counts.
  The image grows to ~59.5 MB.
* **`ata_read_multi()`**: multi-sector ATA PIO read (one command for up to 128
  sectors) instead of one command per sector.
* **H34 probe** reads the first 64 sectors of `vmlinuz-lts`, validates the
  `HdrS` signature at 0x202 and reports:

```
h34         : bzImage HdrS setup=39 code32=100000 bytes=10961920
```

* `e2e-kvm.sh` asserts that marker (and the existing H35 one).
* `build_user.sh` skips the native unixsock run when a root-owned
  `/tmp/rudy.sock` cannot be removed, instead of failing the build.

## Verified (same WSL invocation as the build)

* `os/tools/e2e-kvm.sh` under real KVM → **PASS 34 / SKIP 0 / FAIL 0**
  (H34 header probe + H35 64-bit guest + NPT/injection/H30/H33).
* `os/tools/e2e-linux.sh` (TCG) → **PASS 191 / SKIP 0 / FAIL 0**.
* kernel.bin **449,884 B = 879 sectors** (padded to 450,048).

## Measured, still open

The **payload loader** (slice B) was implemented and then removed for safety:
copying the protected-mode part into guest memory stalls at **LBA 41320**, with
both 64-sector and 32-sector chunk sizes, so it is not a chunk-size artefact.
Setup sectors load fine (40/40) and the header probe works; the next task is to
find why the ATA PIO transfer of that LBA never returns, then load the payload,
fill `boot_params` and enter the 32-bit decompressor. Initramfs loading and the
H34 guest boot are still unverified.
