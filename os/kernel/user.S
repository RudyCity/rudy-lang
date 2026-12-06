/* RudyOS v0.2 - ring-3 entry/return primitives.
 *
 * Segment selectors come from kernel/gdt.c:
 *   0x08  kernel code (DPL 0)
 *   0x10  kernel data (DPL 0)
 *   0x18  user code   (DPL 3) -> selector 0x1B with RPL 3
 *   0x20  user data   (DPL 3) -> selector 0x23 with RPL 3
 */

.code64
.section .text
.p2align 4

/* void enter_user(u64 entry, u64 user_rsp) -- never returns.
 *
 * rdi = entry point, rsi = initial user stack pointer.
 * Switches to the user data segment, fabricates the iretq frame and drops to
 * ring 3 with interrupts enabled (IF) and IOPL 0.
 */
.global enter_user
.type enter_user, @function
enter_user:
    movw $0x23, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs

    pushq $0x23            /* SS = user data (DPL 3) */
    pushq %rsi             /* RSP = user stack */
    pushq $0x202           /* RFLAGS: IF set, IOPL 0 */
    pushq $0x1B            /* CS = user code (DPL 3) */
    pushq %rdi             /* RIP = entry point */
    iretq
.size enter_user, . - enter_user

/* void user_return(u64 kernel_rsp, u64 kernel_rip, u64 code) -- never returns.
 *
 * rdi = suspended kernel stack pointer, rsi = resume address in elf_exec,
 * rdx = process exit code. Called by the DPL-3 int 0x80 SYS_EXIT handler.
 * int 0x80 entered through an interrupt gate with IF cleared, and the kernel
 * shell expects interrupts enabled, so STI before jumping back.
 */
.global user_return
.type user_return, @function
user_return:
    movq %rdi, %rsp        /* back onto the suspended kernel stack */
    movw $0x10, %ax        /* kernel data segment */
    movw %ax, %ds
    movw %ax, %es
    movq %rdx, %rax        /* rax = exit status */
    sti
    jmp *%rsi
.size user_return, . - user_return
