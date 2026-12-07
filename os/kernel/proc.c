/* RudyOS v0.4 process creation: one address space per user task.
 *
 * Every page space contains the full kernel identity map, so syscalls run with
 * the current task's CR3 and dereference user pointers directly; only the user
 * mappings differ per process. A task starts in ring 0 (task bootstrap), loads
 * its CR3, points the TSS/kernel-syscall stack at its own kernel stack and
 * iretq's into ring 3 via enter_user().
 */
#include "rudyos.h"
#include "task.h"
#include "paging.h"
#include "ramfs.h"
#include "proc.h"

static u64 g_kernel_cr3;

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
    enter_user(t->user_entry, t->user_rsp);
}

int proc_exec(const char *path, const char *const argv[], int argc)
{
    const u8 *blob = NULL;
    u32 len = 0;
    u64 cr3 = 0, entry = 0, rsp = 0;
    u64 frames[16];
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
                       frames, 16, &nframes, &entry, &rsp) != 0) {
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
    t->is_user = 1;
    t->brk = 0;
    t->mmap_next = 0;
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
        task_block_wait(pid);
    }
}

void proc_exit_current(int code)
{
    Task *t = task_current();
    if (t == NULL || !t->is_user) {
        kprintf("[user] exit from a kernel task (code %d)\n", code);
        task_exit();
    }
    task_exit_code(code);
    for (;;) __asm__ volatile("hlt");
}

/* Map user pages for the current process. Kernel tasks keep the legacy
 * identity-map behaviour so the boot shell still works during the migration. */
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
            memset((void *)(usize)phys, 0, (usize)PAGING_2M);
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
