/* RudyOS v0.2 - ring-3 entry/return primitives.
 *
 * Segment selectors come from kernel/gdt.c:
 *   0x08  kernel code (DPL 0)
 *   0x10  kernel data (DPL 0)
 *   0x18  user code   (DPL 3) -> selector 0x1B with RPL 3
 *   0x20  user data   (DPL 3) -> selector 0x23 with RPL 3
 *
 * Loading a data segment selector in 64-bit mode replaces the hidden base with
 * the descriptor base (0) for FS/GS, clobbering the MSR-set base a program uses
 * for TLS. Both entry helpers therefore save/restore MSR 0xC0000100 around the
 * segment stores.
 */

.code64
.section .text
.p2align 4

.macro SAVE_FS_BASE
    movl $0xC0000100, %ecx
    rdmsr
    movl %eax, %r8d
    movl %edx, %r9d
.endm

.macro RESTORE_FS_BASE
    movl $0xC0000100, %ecx
    movl %r8d, %eax
    movl %r9d, %edx
    wrmsr
.endm

/* void enter_user3(u64 entry, u64 user_rsp, u64 rax_value) -- never returns.
 * Same as enter_user() but starts ring 3 with a chosen RAX, which is how a
 * fork/clone child observes its zero return value. */
.global enter_user3
.type enter_user3, @function
enter_user3:
    movq %rdx, %r10            /* keep the RAX value; segment loads clobber AX */
    SAVE_FS_BASE
    movw $0x23, %cx
    movw %cx, %ds
    movw %cx, %es
    movw %cx, %fs
    movw %cx, %gs
    RESTORE_FS_BASE

    pushq $0x23
    pushq %rsi
    pushq $0x202
    pushq $0x1B
    pushq %rdi
    movq %r10, %rax
    iretq
.size enter_user3, . - enter_user3

/* void enter_user_regs(entry, rsp, rax, regs) -- ring-3 with inherited
 * callee-saved registers (rbx,rbp,r12..r15) for a fork child. */
.global enter_user_regs
.type enter_user_regs, @function
enter_user_regs:
    movq %rdx, %r10            /* rax value */
    movq 0(%rcx), %rbx
    movq 8(%rcx), %rbp
    movq 16(%rcx), %r12
    movq 24(%rcx), %r13
    movq 32(%rcx), %r14
    movq 40(%rcx), %r15
    SAVE_FS_BASE
    movw $0x23, %cx
    movw %cx, %ds
    movw %cx, %es
    movw %cx, %fs
    movw %cx, %gs
    RESTORE_FS_BASE
    pushq $0x23
    pushq %rsi
    pushq $0x202
    pushq $0x1B
    pushq %rdi
    movq %r10, %rax
    iretq
.size enter_user_regs, . - enter_user_regs

/* void enter_user(u64 entry, u64 user_rsp) -- never returns.
 *
 * rdi = entry point, rsi = initial user stack pointer.
 * Switches to the user data segment, fabricates the iretq frame and drops to
 * ring 3 with interrupts enabled (IF) and IOPL 0.
 */
.global enter_user
.type enter_user, @function
enter_user:
    SAVE_FS_BASE
    movw $0x23, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    RESTORE_FS_BASE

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
