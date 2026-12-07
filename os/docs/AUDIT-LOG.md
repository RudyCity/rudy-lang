# RudyOS docs audit log

Why this file exists: the RudyOS documents carried a mixture of 0.1.0/0.2.0/0.3.0
numbers, and some claims no longer matched the tree or the committed evidence.
This log records **how each number in the docs was measured** and **what was
changed**, so the next update starts from measured values instead of copying the
previous paragraph.

Audit date: 2026-12-07. Baseline commit: `7fbeae4` (the v0.3.0 tree).

`os/build/` is git-ignored and is rewritten by every build; the values below are
therefore recorded with their timestamp. Re-measure after a build — and after the
v0.4 process-model work merges, since it changes the kernel size.

## Measurements

| Claim | Measured value | Command |
|---|---|---|
| Kernel size, v0.3.0 WSL build (GCC 13.3.0) | 321,692 bytes = 629 sectors, padded to 322,048 | `wsl -e bash -lc 'cd /mnt/g/project/rudy-lang && stat -c %s os/build/kernel.bin'` after a WSL build; the sector count is also in `os/docs/evidence/boot-serial.log` (`kernel: 629 sectors`) |
| Kernel size, v0.4 (processes + ext2 + RFS, WSL GCC 13.3.0) | 349,396 bytes = 683 sectors, padded to 349,696 | `stat -c %s os/build/kernel.bin` after the 2026-12-07 RFS build; sector count `ceil(349396/512)` |
| Kernel size, Docker build stage (Debian GCC 12.2.0) | 321,484 bytes = 628 sectors | same `stat` on the 2026-12-07 05:38 artifact; `readelf -p .comment os/build/console.o` → `GCC: (Debian 12.2.0-14+deb12u1) 12.2.0`; `os/build/checksums.txt` → `source_date_epoch: 0` |
| Disk image (v0.4 + ext2 + scratch) | 4,194,304 bytes (4 MiB) | `stat -c %s os/build/rudyos.img`; layout: kernel LBA 64, busybox LBA 2048, ext2 LBA 4096, scratch LBA 6144..6151 |
| ext2 volume | 1,048,576 bytes (2,048 sectors = 1,024 x 1 KiB blocks, 128 inodes) | `stat -c %s os/build/ext2.img`; geometry printed at boot: `ext2 : mounted at LBA 4096: 1024 blocks x 1024 bytes, 128 inodes` |
| Boot stages | stage1 512 bytes, stage2 1,112 bytes | `stat -c %s os/build/stage1.bin os/build/stage2.bin` |
| Demo blobs | `hello.elf` 4,560 bytes, `capp.elf` 4,688 bytes | `stat -c %s os/build/hello.elf os/build/capp.elf` |
| Busybox payload | 1,025,960 bytes, 2,004 sectors, SHA-256 `6d4ae568…632a4c` | `stat -c %s os/build/busybox`; `sha256sum os/build/busybox` |
| Busybox ramfs entry | 1,026,048 bytes (sector-padded) | `os/docs/evidence/boot-serial.log`: `/bin/busybox len=1026048` |
| ext2 volume | 1,048,576 bytes (2,048 sectors = 1,024 x 1 KiB blocks) at LBA 4096 | `stat -c %s os/build/ext2.img`; boot line `ext2 : mounted at LBA 4096: 1024 blocks x 1024 bytes` |
| Writable RFS volume | LBA 6144, 2,048 sectors (1 MiB); 32-entry flat namespace, append-only data | boot line `rfs : mounted at LBA 6144 (2048 sectors), N files`; shell demo writes/reads/lists `/disk/hello.txt`, exit 0 |
| Writable scratch sector | LBA 8191; counter persists across boots | boot serial: `disk : scratch persisted across boot: counter N` then `wrote scratch LBA 8191 ... counter N+1` |
| `e2e.ps1` check count | 37 | counted in os/tools/e2e.ps1 after the v0.4 storage/RFS and v0.5 signal work |
| Evidence artifact hashes | see `EVIDENCE.md`; `boot-serial.log` was the only changed row | `sha256sum os/docs/evidence/*` |
| Desktop bright-pixel regions | see `EVIDENCE.md` §Desktop | `python os/tools/regionqa.py os/docs/evidence/desktop.png` (Python 3.14) |
| Toolchain versions | QEMU 11.1.93, WSL Ubuntu 24.04.1, GCC 13.3.0, ld/as 2.42, host Python 3.14.0 | `qemu-system-x86_64.exe --version`; `head -3 /etc/os-release`; `gcc --version`; `ld --version`; `as --version`; `python --version` |

## Discrepancies found and fixed

1. **0.3.0 kernel size.** `README.md` claimed 59,948 bytes / 118 sectors and the
   disk layout said the same. That was a v0.2-era figure; the v0.3.0 kernel is
   321,692 bytes / 629 sectors (evidence banner). Fixed in `README.md` and in the
   `EVIDENCE.md` disk layout (which still said 57,996 bytes / 114 sectors).
2. **Roadmap numbering.** `README.md §8` (v0.3 = storage, v0.4 = compatibility
   layers) contradicted `APP-COMPAT-ROADMAP.md §4` (0.3 = scheduler/fork, 0.4 =
   sockets/signals, 0.5 = KVM, 0.6 = Android). One canonical sequence is now
   defined once in `README.md §8` and the roadmap document defers to it:
   0.1.0 / 0.2.0 / 0.3.0 done, **v0.4 = process model (in progress)**, v0.5
   sockets+signals, v0.6 KVM, v0.7 Android, v0.8 optional Wine, v1.0 production.
3. **Build tooling.** The docs now state that the image/blob steps are Rudy
   programs (`image.rdy`/`emit_blob.rdy`, commit `c3f8ce1`) with POSIX shell
   twins for clean checkouts; Python remains only an optional host helper for
   screenshots/QA. No document tells users to run Python to build.
4. **ATA app-image address.** `ARCHITECTURE.md` and `EVIDENCE.md` said the app
   image is read into `0x01000000`; `os/kernel/ata.c` uses
   `APP_IMAGE_ADDR 0x0C000000` (moved in `244883d` because the old address
   collided with the user `mmap` window). Fixed.
5. **Evidence freshness.** All five artifacts are from the 2026-12-07 v0.3.0 run
   (05:06, `desktop.png` 05:13), not 2026-12-06; the `boot-serial.log` hash row
   was recomputed (the other four matched), and the pre-fix fault transcript is
   now labelled as the diagnostic trail rather than a verified result.
6. **"Bare metal" claim.** `README.md` said RudyOS "boots on bare metal"; there
   is no physical-hardware boot evidence yet, so it now says QEMU/SeaBIOS and
   points at the limitation.
7. **0.1.0 vs current artifacts.** The README §1 baseline values (JSON
   `"version":"0.1.0"`) are now explicitly marked as the recorded 0.1.0
   baseline, with the checked-in files identified as the current v0.3.0 run.

## Known moving target

v0.4 is landing incrementally, and every step that adds code changes the kernel
size. Commit `9aa4679` (v0.4 M2, cooperative scheduler) records the kernel at
326,788 bytes / 639 sectors (327,168 padded), versus 321,692 / 629 for the
v0.3.0 tree (`7fbeae4`); the paging/ext2/proc work in the working tree will move
it again. The sizes in `README.md`, `ARCHITECTURE.md` and `EVIDENCE.md` describe
the committed **v0.3.0** tree on purpose; re-measure with
`stat -c %s os/build/kernel.bin` and update them when the v0.4 milestone is
declared done.
