.code64
.section .text.entry
.global kentry
.global __bss_start
.global __bss_end

kentry:
    /* rdi = boot info pointer */
    movq $0x90000, %rsp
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
