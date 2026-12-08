/* RudyOS v0.4 process creation and address spaces.
 *
 * Every page space contains the full kernel identity map, so syscalls run with
 * the current task's CR3 and dereference user pointers directly; only the user
 * mappings differ per process. A task starts in ring 0 (task bootstrap), loads
 * its CR3, points the TSS/kernel-syscall stack at its own kernel stack and
 * iretq's into ring 3 via enter_user3().
 *
 * User virtual windows are kept outside the physical frame-pool range
 * (16..128 MiB): image at 4 MiB, heap at 6..16 MiB, stack and mmap above
 * 512 MiB. Otherwise the kernel's identity-map access to a frame would be
 * shadowed by a user mapping at the same virtual address.
 */
#include "rudyos.h"
#include "task.h"
#include "paging.h"
#include "ramfs.h"
#include "proc.h"
#include "pipe.h"

static u64 g_kernel_cr3;

/* First heap page: right after the loaded image, 2 MiB aligned so the paging
 * layer can map whole pages. The heap window ends at the frame-pool base
 * (64 MiB), so user virtual addresses never overlap the frames the kernel
 * reaches through the identity map. */
static u64 brk_base_for(u64 image_end)
{
    u64 base = (image_end + PAGING_2M - 1) & ~(PAGING_2M - 1);
    if (base < 0x00800000ULL) base = 0x00800000ULL;
    return base;
}

static void set_heap_window(Task *t, u64 image_end)
{
    t->brk = 0;
    t->brk_base = brk_base_for(image_end);
    t->brk_limit = PAGING_2M_BASE;
    if (t->brk_limit <= t->brk_base) t->brk_limit = t->brk_base + 0x01000000ULL;
}


void proc_init(u64 usable_top)
{
    if (usable_top > PAGING_IDENTITY_TOP) usable_top = PAGING_IDENTITY_TOP;
    usable_top &= ~(PAGING_2M - 1);
    paging_init(usable_top);
    g_kernel_cr3 = paging_space_current();
    kprintf("[proc] paging: kernel cr3=%x, pools 12-16 MiB tables + 16 MiB..%u MiB frames\n",
            (unsigned)g_kernel_cr3, (unsigned)(usable_top / (1024 * 1024)));
}

u64 proc_kernel_cr3(void) { return g_kernel_cr3; }

static void user_bootstrap(void *arg)
{
    Task *t = task_current();
    (void)arg;
    if (t == NULL) return;
    paging_space_load(t->cr3);
    tss_set_kernel_stack(t->kstack_top);
    enter_user_regs(t->user_entry, t->user_rsp, t->user_rax, t->user_regs);
}

int proc_exec(const char *path, const char *const argv[], int argc)
{
    const u8 *blob = NULL;
    u32 len = 0;
    u64 cr3 = 0, entry = 0, rsp = 0;
    u64 frames[16];
    u64 image_end = 0;
    int nframes = 0, i;
    Task *t;

    if (ramfs_lookup(path, &blob, &len) != 0 || blob == NULL) {
        kprintf("[user] exec %s: not found\n", path);
        return -1;
    }
    if (paging_space_create(&cr3) != 0) {
        kprintf("[user] exec %s: no page space\n", path);
        return -2;
    }
    if (elf_load_space(blob, len, cr3, argv, argc,
                       frames, 16, &nframes, &entry, &rsp, &image_end) != 0) {
        kprintf("[user] exec %s: load failed\n", path);
        if (nframes > 0) {
            for (i = 0; i < nframes; i++) paging_free_2m(frames[i]);
        }
        paging_space_destroy(cr3);
        return -3;
    }
    t = task_create("user", user_bootstrap, NULL);
    if (t == NULL) {
        paging_space_destroy(cr3);
        return -4;
    }
    t->cr3 = cr3;
    t->user_entry = entry;
    t->user_rsp = rsp;
    t->user_rax = 0;
    t->is_user = 1;
    set_heap_window(t, image_end);
    t->mmap_next = 0;
    t->fs_base = 0;
    t->first_ms = 0;
    t->nframes = nframes;
    for (i = 0; i < nframes; i++) t->frames[i] = frames[i];
    strncpy(t->name, path[0] == '/' ? path + 1 : path, TASK_NAME_LEN - 1);
    kprintf("[user] exec %s entry=%p (pid %d cr3=%x)\n", path,
            (void *)(usize)entry, t->pid, (unsigned)cr3);
    return t->pid;
}

int proc_wait(int pid)
{
    for (;;) {
        Task *c = task_get(pid);
        if (c == NULL) return -1;
        if (c->state == TASK_ZOMBIE) {
            int code = c->exit_code;
            kprintf("[user] exited code=%d\n", code);
            task_reap(c);
            return code;
        }
        task_block(WAIT_CHILD, pid);
    }
}

void proc_exit_current(int code)
{
    Task *t = task_current();
    if (t == NULL || !t->is_user) {
        kprintf("[user] exit from a kernel task (code %d)\n", code);
        task_exit();
    }
    syscall_close_all_fds();
    task_exit_code(code);
    for (;;) __asm__ volatile("hlt");
}

/* ------------------------------------------------------- fork / exec / clone */

/* Copy every user page of `parent` into the child's fresh space. */
static int copy_user_pages(Task *child, Task *parent)
{
    u64 va = USER_BASE;
    u64 frames[16];
    int nf = 0;
    while (paging_user_page_next(parent->cr3, &va) == 0) {
        u64 phys;
        u64 src;
        u64 shphys;
        if (va >= USER_LIMIT) break;
        shphys = shm_phys_for(va, parent->pid);
        if (shphys != 0) {
            /* Shared mapping: map the same frame into the child. It is not
             * added to child->frames, so it survives either side's exit. */
            if (paging_map_2m(child->cr3, va, shphys, 1) != 0) return -1;
            va += PAGING_2M;
            continue;
        }
        phys = paging_alloc_2m();
        if (phys == 0) return -1;
        src = paging_translate(parent->cr3, va);
        if (src == 0) { paging_free_2m(phys); return -1; }
        memcpy(paging_map_phys(phys), paging_map_phys(src), (usize)PAGING_2M);
        if (paging_map_2m(child->cr3, va, phys, 1) != 0) {
            paging_free_2m(phys);
            return -1;
        }
        if (nf < 16) frames[nf++] = phys;
        va += PAGING_2M;
    }
    child->nframes = nf;
    {
        int i;
        for (i = 0; i < nf; i++) child->frames[i] = frames[i];
    }
    return 0;
}

/* fork(): private copy of the address space; child returns 0 from the syscall.
 * clone(CLONE_VM)/vfork(): shared address space and stack (cr3_shared); the
 * child must exec immediately and the caller blocks until it does. */
int proc_fork(u64 user_rip, u64 user_rsp, int share_vm, u64 child_stack)
{
    Task *parent = task_current();
    Task *child;
    u64 cr3 = 0;
    int i;

    if (parent == NULL || parent->cr3 == 0) return -1;
    if (!share_vm) {
        if (paging_space_create(&cr3) != 0) return -2;
    }
    child = task_create("child", user_bootstrap, NULL);
    if (child == NULL) {
        if (!share_vm) paging_space_destroy(cr3);
        return -3;
    }
    child->is_user = 1;
    child->cr3 = share_vm ? parent->cr3 : cr3;
    child->cr3_shared = share_vm ? 1 : 0;
    child->user_entry = user_rip;
    child->user_rsp = (share_vm && child_stack != 0) ? child_stack : user_rsp;
    child->user_rax = 0;
    child->brk = parent->brk;
    child->brk_base = parent->brk_base;
    child->brk_limit = parent->brk_limit;
    child->mmap_next = parent->mmap_next;
    child->fs_base = task_cpu_fs_base();   /* parent is the running task */
    syscall_fork_regs(child->user_regs);   /* inherit rbx/rbp/r12..r15 */
    child->first_ms = 0;
    child->ppid = parent->pid;
    for (i = 0; i < TASK_MAX_FDS; i++) {
        child->fds[i] = parent->fds[i];
        if (child->fds[i].kind == FD_PIPE_R) pipe_ref(child->fds[i].idx, 0);
        else if (child->fds[i].kind == FD_PIPE_W) pipe_ref(child->fds[i].idx, 1);
    }
    /* v0.5: handlers and the blocked mask are inherited, pending signals are
     * not (they belong to the process they were sent to). */
    child->sig = parent->sig;
    child->sig.pending = 0;
    /* inherit the working directory (fchdir/chdir state) */
    {
        int ci;
        for (ci = 0; ci < TASK_FD_PATH_LEN; ci++) {
            child->cwd[ci] = parent->cwd[ci];
            if (parent->cwd[ci] == 0) break;
        }
        child->cwd[TASK_FD_PATH_LEN - 1] = 0;
    }
    if (!share_vm && copy_user_pages(child, parent) != 0) {
        child->state = TASK_FREE;
        paging_space_destroy(cr3);
        return -4;
    }
    kprintf("[proc] fork pid %d -> %d%s\n", parent->pid, child->pid,
            share_vm ? " (shared)" : "");
    return child->pid;
}

/* execve() on the current process: build a new space, load the image, load the
 * new CR3, free the old space (unless shared with a vfork parent), then let the
 * syscall return path iretq into the new program. */
int proc_execve_current(const char *path, const char *const argv[], int argc,
                        u64 *entry_out, u64 *rsp_out)
{
    Task *t = task_current();
    const u8 *blob = NULL;
    u32 len = 0;
    u64 cr3 = 0, entry = 0, rsp = 0;
    u64 frames[16];
    u64 image_end = 0;
    int nframes = 0, i;
    u64 old_cr3;
    u64 old_frames[16];
    int old_nframes;

    if (t == NULL || !t->is_user) return -1;
    if (ramfs_lookup(path, &blob, &len) != 0 || blob == NULL) return -2;
    if (paging_space_create(&cr3) != 0) return -3;
    if (elf_load_space(blob, len, cr3, argv, argc,
                       frames, 16, &nframes, &entry, &rsp, &image_end) != 0) {
        if (nframes > 0) {
            for (i = 0; i < nframes; i++) paging_free_2m(frames[i]);
        }
        paging_space_destroy(cr3);
        return -4;
    }

    old_cr3 = t->cr3;
    old_nframes = t->nframes;
    for (i = 0; i < old_nframes && i < 16; i++) old_frames[i] = t->frames[i];

    t->cr3 = cr3;
    t->cr3_shared = 0;
    t->nframes = nframes;
    for (i = 0; i < nframes; i++) t->frames[i] = frames[i];
    t->user_entry = entry;
    t->user_rsp = rsp;
    t->user_rax = 0;
    set_heap_window(t, image_end);
    t->mmap_next = 0;
    t->fs_base = 0;
    strncpy(t->name, path[0] == '/' ? path + 1 : path, TASK_NAME_LEN - 1);
    /* v0.5: execve resets caught handlers to SIG_DFL and drops pending signals
     * (Linux keeps SIG_IGN and the blocked mask). */
    t->sig.pending = 0;
    for (i = 1; i < RUDY_NSIG; i++) {
        if (t->sig.act[i].handler != 1ULL) {
            t->sig.act[i].handler = 0;
            t->sig.act[i].flags = 0;
            t->sig.act[i].restorer = 0;
        }
    }
    paging_space_load(cr3);
    tss_set_kernel_stack(t->kstack_top);

    /* CR3 now points at the new space, so the old tables/frames are idle. */
    if (old_cr3 != 0 && old_cr3 != g_kernel_cr3) {
        for (i = 0; i < old_nframes && i < 16; i++) {
            if (old_frames[i] != 0) paging_free_2m(old_frames[i]);
        }
        paging_space_destroy(old_cr3);
    }

    /* A vfork/clone(CLONE_VM) parent is blocked until the child execs. */
    {
        Task *parent = task_get(t->ppid);
        if (parent != NULL && parent->state == TASK_BLOCKED &&
            parent->wait_kind == WAIT_CHILD &&
            (parent->wait_arg == -1 || parent->wait_arg == t->pid)) {
            parent->wait_kind = WAIT_NONE;
            parent->state = TASK_READY;
        }
    }
    *entry_out = entry;
    *rsp_out = rsp;
    kprintf("[user] execve %s entry=%p (pid %d cr3=%x)\n", path,
            (void *)(usize)entry, t->pid, (unsigned)cr3);
    return 0;
}

/* Map user pages for the current process (brk/mmap). Kernel tasks keep the
 * legacy identity-map behaviour so the boot shell still works. */
int proc_user_map(u64 addr, u64 size, int writable)
{
    Task *t = task_current();
    u64 start, end, va;
    if (size == 0) return 0;
    if (t == NULL || t->cr3 == 0) return user_map(addr, size, writable);
    if (addr < USER_BASE) return -1;      /* never remap the kernel identity map */
    start = addr & ~(PAGING_2M - 1);
    end = (addr + size + PAGING_2M - 1) & ~(PAGING_2M - 1);

    for (va = start; va < end; va += PAGING_2M) {
        if (paging_is_user(t->cr3, va)) continue;
        {
            u64 phys = paging_alloc_2m();
            if (phys == 0) return -1;
            memset(paging_map_phys(phys), 0, (usize)PAGING_2M);
            if (paging_map_2m(t->cr3, va, phys, writable) != 0) {
                paging_free_2m(phys);
                return -1;
            }

            if (t->nframes < 16) {
                t->frames[t->nframes] = phys;
                t->nframes += 1;
            }
        }
    }
    return 0;
}
