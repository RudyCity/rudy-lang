/* Cooperative context switch for RudyOS v0.4 task scheduling.
 *
 * void task_switch(u64 *old_rsp, u64 new_rsp);
 *
 * Saves the SysV callee-saved registers on the current kernel stack, stores
 * RSP through old_rsp, loads new_rsp and returns into the other task.  A fresh
 * task's stack is crafted by task_create() so this `ret` lands in
 * task_bootstrap with the 16-byte ABI alignment a C function expects. */
.code64
.section .text
.p2align 4

.global task_switch
.type task_switch, @function
task_switch:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)          /* *old_rsp = current RSP */
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
.size task_switch, . - task_switch
