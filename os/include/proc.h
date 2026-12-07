/* RudyOS v0.4 process API: one address space per user process.
 *
 * The kernel identity map is copied into every page space, so a syscall can
 * keep running with the current task's CR3 and dereference user pointers
 * directly. Only user mappings differ per process.
 */
#ifndef PROC_H
#define PROC_H

#include "rudyos.h"

/* Set up the paging pools. usable_top is the end of contiguous usable RAM
 * below 4 GiB; the pools live in [16 MiB, usable_top). Must be called once at
 * boot before any user process is created. */
void proc_init(u64 usable_top);

/* The kernel's identity-map CR3, saved at proc_init(). */
u64  proc_kernel_cr3(void);

/* Create a ring-3 process from a ramfs file. Returns the pid (>0) or a
 * negative error. The caller normally waits with proc_wait(). */
int  proc_exec(const char *path, const char *const argv[], int argc);

/* Block until the child exits and reap it; returns its exit code or -1. */
int  proc_wait(int pid);
int  proc_fork(u64 user_rip, u64 user_rsp, int share_vm, u64 child_stack);
int  proc_execve_current(const char *path, const char *const argv[], int argc,
                        u64 *entry_out, u64 *rsp_out);

/* Terminate the current task (zombie) with the given status. Never returns. */
void proc_exit_current(int code) __attribute__((noreturn));

/* Map user pages for the current process. With a kernel task (or the boot
 * identity map) this falls back to the legacy user_map() path. */
int  proc_user_map(u64 addr, u64 size, int writable);

/* Load a static ELF64 blob into a fresh page space (implementation lives in
 * elf.c because it owns the parser and the initial-stack layout). The 2 MiB
 * frames it allocates are recorded in frames[] so the reaper can free them. */
int  elf_load_space(const u8 *blob, u32 len, u64 cr3,
                    const char *const argv[], int argc,
                    u64 *frames, int max_frames, int *nframes,
                    u64 *entry_out, u64 *rsp_out, u64 *image_end_out);

#endif
