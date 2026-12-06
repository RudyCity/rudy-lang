.code64
.section .text.entry
.global kentry
.global __bss_start
.global __bss_end

kentry:
    /* Kernel stack. 0x90000 used to be safe, but .bss now reaches ~0x8F000
     * (task slots, e1000 buffers, ramfs state) and an overflow into .bss shows
     * up as a mystery #GP. 0x300000 is clear of the ramfs arena (1 MiB), the
     * v0.4 task-stack arena (2 MiB) and the user image (4 MiB). */
    movq $0x300000, %rsp
    xorq %rbp, %rbp
    movq %rdi, %rbx

    /* enable SSE/SSE2 so compiler-generated code is legal */
    movq %cr0, %rax
    andq $~0x4, %rax          /* clear EM (emulation) */
    orq  $0x2, %rax           /* set MP */
    movq %rax, %cr0
    movq %cr4, %rax
    orq  $0x600, %rax         /* OSFXSR | OSXMMEXCPT */
    movq %rax, %cr4
    fninit

    /* zero .bss */
    leaq __bss_start(%rip), %rdi
    leaq __bss_end(%rip), %rcx
    subq %rdi, %rcx
    xorq %rax, %rax
    rep stosb

    /* keep boot info pointer in first argument and call kmain */
    movq %rbx, %rdi
    call kmain

1:  cli
    hlt
    jmp 1b
