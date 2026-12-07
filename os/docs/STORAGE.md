# RudyOS storage — current state and next steps

## What exists (verified 2026-12-07)

- **ATA PIO block device** (`kernel/ata.c`): 28-bit LBA reads over the primary
  channel, used for the busybox app image (LBA 2048) and now for an ext2 volume.
- **Read-only ext2 driver** (`kernel/ext2.c`, host test `os/tests/ext2_test.c`
  with 179 assertions): superblock/geometry validation, inode table, path
  lookup, direct + single + double indirect reads, linear directory scan.
  Deliberately freestanding: no allocation, one static block buffer, so a single
  filesystem is mounted at a time and calls must not nest.
- **A real ext2 volume in the disk image**: `os/tools/build.sh` creates a 1 MiB
  ext2 filesystem with `mke2fs -t ext2 -b 1024 -I 128 -O
  ^has_journal,^resize_inode,^dir_index -U 00000000-... -d os/build/ext2root` and
  `image.rdy`/`image.sh` place it at LBA 4096. The kernel mounts it at boot and
  the boot demo prints the geometry, root entries, `/hello.txt` and
  `/docs/readme.txt` contents (asserted by `e2e.ps1`/`e2e-linux.sh`).
- **Linear scan only**: the volume is created with `^dir_index`, symlinks are not
  followed, extents/triple-indirect are unsupported.
- **ATA write path** (`ata_write_sectors`: WRITE SECTORS + FLUSH CACHE) and a
  reserved **8-sector scratch area at LBA 6144**, right after the ext2 volume.
  `kernel/scratch.c` reads it at boot, prints whether the previous boot's write
  survived, then writes a magic word + incrementing counter back. Two boots of
  the same un-rebuilt image prove the write path and persistence:
  `scratch persisted across boot: counter N` followed by `wrote scratch LBA
  6144 ... (counter N+1)`. `e2e.ps1`/`e2e-linux.sh` assert the write markers.

Disk layout of the 3 MiB image:

```
LBA 0        stage 1 (512 B)
LBA 1..      stage 2 (1,112 B padded)
LBA 64..     kernel flat binary (340,996 B = 667 sectors)
LBA 2048..   busybox app image (2,004 sectors)
LBA 4096..   ext2 volume (2,048 sectors = 1 MiB)
```

## Wiring ext2 into the VFS (next step)

The boot demo reads files directly through `ext2_lookup`/`ext2_read_file`. The
next step is to make the syscall layer serve paths from it:

1. Add a backing-store discriminator to the fd table: `FD_RAMFS` today; add
   `FD_EXT2` storing `{ inode, offset }` and serve `read`/`lseek`/`fstat`
   through `ext2_read_file`/`ext2_file_size`.
2. `open`/`stat`/`execve`/`getdents64` first ask ext2 (real directories:
   `/bin`, `/etc`, `/docs`) and fall back to the synthetic ramfs layer. This
   replaces the `/bin/<applet>` kernel alias with real files and gives
   `busybox ls /` real directory output.
3. `execve` loads the ELF blob from the ext2 fd instead of the ramfs arena; that
   removes the 1 MB ATA preload hack and lets an arbitrary number of programs
   live on disk.


## ext2 mounted read-only at /ext2 (done, verified through the VFS)

`kernel/ext2_vfs.c` owns the one mounted `Ext2Fs` and exposes it to user space as
`/ext2` (read-only). `open`/`read`/`close`/`lseek`/`fstat`/`stat`/`getdents64`
work on ext2 files, writes return `EROFS`, and busybox can use it directly:

```
ext2        : /ext2 mounted read-only for the VFS
demo        : busybox ls /ext2 exit=0            -> hello.txt, lost+found
demo        : busybox cat /ext2/hello.txt exit=0 -> Hello from the ext2 volume on RudyOS!
```

The kernel-side demo also seeds a `.rdy` script into the volume at build time;
the static Rudy runtime reads it from `/ext2` and the script reads
`/ext2/hello.txt` again through the VFS:

```
[user] exec /bin/rudy entry=0x4024a9 (pid 27 cr3=c00000)
ext2-rdy-ok
Hello from the ext2 volume on RudyOS!
demo        : rudy ext2 script exit=0
```

`sendfile(2)` is implemented as a bounded read/write loop so busybox `cat` does
not fall back to an unknown syscall. Limits unchanged: single mounted ext2,
linear directory scan, no symlinks, no extents/triple-indirect, no writes.

## ext2 in-place write (done, verified with e2fsck)

ext2 is no longer strictly read-only: `ext2_write_file_inplace()` overwrites an
existing regular file's first direct data block and updates the inode size, then
flushes both through `ata_write_sectors`. It deliberately touches no bitmaps and
no directory entries, so the volume stays consistent.

Verified 2026-12-07:
* boot serial - `ext2 write : /write.txt updated in place`, the follow-up read
  shows `31 bytes: modified by RudyOS ext2 write!`, and busybox
  `cat /ext2/write.txt` prints the new content;
* host-side `e2fsck -fn` on the ext2 partition extracted from the booted image:
  `16/128 files (0.0% non-contiguous), 39/1024 blocks`, **exit status 0** -
  the filesystem is clean after the write.

Limits: no file creation/deletion, no block or inode allocation, no growth past
the first direct block, no directory changes. Those (bitmaps + inode table +
directory entries) remain the next write milestone; the RFS driver already does
full create/append/unlink on its own volume.

## FAT12 mounted read-only at /fat (done, verified through the VFS)

`kernel/fat.c` mounts a 1.44 MB FAT12 image the build places at LBA 18432 and
exposes it as `/fat`: root-directory enumeration, 8.3 lookup, cluster-chain
reads, `stat`/`fstat` and `getdents64`; writes return `EROFS`. The image is
generated by `os/tools/make_fat12.py` (Python host glue: RudyLang's file object
still has no byte-oriented write, which is the tracked gap - the kernel side is
C like the rest of the OS) and contains `HELLO.TXT` and `DEMO.RDY`.

```
fat         : /fat mounted read-only for the VFS
demo        : busybox ls /fat exit=0             -> DEMO.RDY, HELLO.TXT
demo        : busybox cat /fat/HELLO.TXT exit=0  -> Hello from the FAT12 volume on RudyOS!
[user] exec /bin/rudy entry=0x4024a9 (pid 31 cr3=c00000)
fat-rdy-ok
Hello from the FAT12 volume on RudyOS!
demo        : rudy fat script exit=0
```

Limits: FAT12 only, one floppy-sized volume, no subdirectories, no long file
names, no writes (both FAT copies are read, never updated).

## Writable filesystem: RFS (done, verified through the VFS)

`kernel/rfs.c` implements a deliberately small writable filesystem on the 1 MiB
area at LBA 6144 (right after the ext2 volume):

```
LBA 6144          superblock ("RFS1" magic, next data sector, entry count)
LBA 6145..6148    directory table: 32 entries x 48 bytes (name, start, sectors, size)
LBA 6149..8190    data area (sector-granular, append-only allocation)
LBA 8191          reserved for the boot-counter persistence proof
```

It is wired into the VFS as a real directory (`/disk`): `open`/`create`/`truncate`,
`read`/`write`/`lseek`, `close`, `stat`/`fstat`, `getdents64` and `unlink` are
served by the RFS driver and can redirect stdin/stdout (`dup2` works on them).
The boot demo drives busybox's shell through that path:

```
echo rfs-data > /disk/hello.txt; cat /disk/hello.txt; ls /disk
  rfs         : mounted at LBA 6144 (2048 sectors), 0 files   (first boot)
  rfs-data                                                   (cat)
  hello.txt                                                  (ls)
  demo        : busybox sh rfs exit=0
```

On the next boot the same image mounts and reports `1 files`, i.e. the file
persisted on disk. Limits, stated honestly: flat namespace (no subdirectories),
32 files, append-only sector allocation (unlink frees the slot, not the sectors),
no permissions, no crash consistency/fsck, single block size. It is a proof that
RudyOS can create, write, read, list and delete files on disk through the Linux
VFS path - not a general-purpose filesystem.

## Remaining storage work

1. **ext2/FAT write** (or an ext2 overlay via a write-back block cache), so the
   read-only volume can be modified in place.
2. Nested directories and path resolution inside a writable FS, reclamation of
   unlinked sectors, and a filesystem checker.
3. Crash consistency: ordered writes + a journal (ext2) or FAT's two-FAT update
   ordering, proven by interrupting a write and re-mounting.## Writable storage notes (raw sector)

**Done:** raw-sector writes and cross-reboot persistence (above). **Not done:**
writing *through a filesystem* - no create/unlink, no inode/bitmap updates, no
journal, no FAT.

Honest scope: ext2 write support is a substantial subsystem (block allocation,
bitmaps, inode/directory updates, journaling or explicit ordering, crash
consistency). Two smaller, real steps first:

1. **ATA write primitive** plus a scratch region: prove sector write → read back
   across a reboot on an image that is not rebuilt (persistence), which is the
   foundation for any filesystem writer.
2. **Tiny writable filesystem** (e.g. a log-structured append-only blob store
   or FAT12-style cluster table) for `/tmp` and `/var/log`, then connect it to
   the VFS write paths (`create`, `write`, `unlink`).

Only after that should ext2 writing (or an ext2 overlay via a write-back block
cache) be attempted; claiming ext2 read-write before those tests would be
dishonest.
