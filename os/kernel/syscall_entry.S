/* RudyOS v0.2 - SYSCALL/SYSRET entry (x86-64 Linux ABI).
 *
 * Linux static binaries use the `syscall` instruction, so RudyOS enables
 * EFER.SCE and routes SYSCALL here. SYSCALL does not switch stacks, so the
 * user RSP is saved and the kernel stack is loaded from g_kernel_rsp0 (the
 * same stack the TSS hands the CPU on interrupts). The return path uses
 * iretq, which lets us keep the GDT layout (user CS 0x1B, user SS 0x23)
 * instead of the restrictive SYSRET selector arithmetic.
 *
 * Frame layout pushed here matches struct Regs in rudyos.h:
 *   rax,rbx,rcx,rdx,rsi,rdi,rbp,r8..r15, vec, err, rip, cs, rflags, rsp, ss
 */
.code64
.section .text
.p2align 4

.extern g_kernel_rsp0
.extern g_user_entry_rsp
.extern syscall_dispatch

.global syscall_entry
.type syscall_entry, @function
syscall_entry:
    /* SYSCALL leaves the user stack in RSP; save it before switching. */
    movq %rsp, g_user_entry_rsp(%rip)
    movq g_kernel_rsp0(%rip), %rsp

    /* Build the iretq frame for the return-to-user path. */
    pushq $0x23                     /* SS  = user data */
    pushq g_user_entry_rsp(%rip)    /* RSP = saved user stack */
    pushq %r11                      /* RFLAGS (SYSCALL saved it in R11) */
    pushq $0x1B                     /* CS  = user code */
    pushq %rcx                      /* RIP = return address (SYSCALL: RCX) */
    pushq $0                        /* err */
    pushq $0x80                     /* vec */

    /* Save the general registers in the struct Regs order (rax first). */
    pushq %r15
    pushq %r14
    pushq %r13
    pushq %r12
    pushq %r11
    pushq %r10
    pushq %r9
    pushq %r8
    pushq %rbp
    pushq %rdi
    pushq %rsi
    pushq %rdx
    pushq %rcx
    pushq %rbx
    pushq %rax

    /* Only now is it safe to clobber RAX: the syscall number is on the stack.
     * (Loading the kernel data selector into AX before saving RAX is what
     * turned every syscall number into 0x10 in the first ring-3 run.) */
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es

    movq %rsp, %rdi
    call syscall_dispatch

    /* User data segments and RAX for the return frame; RAX itself is restored
     * by the final pop. */
    movw $0x23, %ax
    movw %ax, %ds
    movw %ax, %es

    popq %rax
    popq %rbx
    popq %rcx
    popq %rdx
    popq %rsi
    popq %rdi
    popq %rbp
    popq %r8
    popq %r9
    popq %r10
    popq %r11
    popq %r12
    popq %r13
    popq %r14
    popq %r15
    addq $16, %rsp                 /* drop vec + err */

    /* DS/ES are already the user selectors (set before the pops); setting
     * them again here via %ax would clobber the syscall return in RAX. */
    iretq
.size syscall_entry, . - syscall_entry
