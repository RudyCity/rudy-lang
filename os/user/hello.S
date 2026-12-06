# os/user/hello.S -- RudyOS userland demo #1.
#
# A real, static, x86-64 Linux ELF built from source by GNU as and linked
# ET_EXEC at 0x400000 (the base RudyOS uses for user code).  No libc: every
# kernel entry is a raw `syscall` instruction.
#
#   write(1, hello_msg, hello_msg_len)
#   getpid() -> manual unsigned itoa in asm -> write(1, "<pid>\n")
#   exit(0)
#
# Syscall ABI: rax = number, rdi/rsi/rdx/r10/r8/r9 = args, result in rax.
#   1 = write, 39 = getpid, 60 = exit.

    .section .text
    .global _start
    .type _start, @function

_start:
    # ---- write(1, "Hello from a static Linux ELF on RudyOS!\n", len) ----
    mov     $1, %eax                # SYS_write
    mov     $1, %edi                # fd = stdout
    lea     hello_msg(%rip), %rsi   # buf
    mov     $hello_msg_len, %edx    # count
    syscall

    # ---- write(1, "pid: ", 5) ----
    mov     $1, %eax                # SYS_write
    mov     $1, %edi                # fd = stdout
    lea     pid_prefix(%rip), %rsi  # buf
    mov     $pid_prefix_len, %edx   # count
    syscall

    # ---- pid = getpid() ----
    mov     $39, %eax               # SYS_getpid
    syscall                         # rax = pid

    # ---- manual decimal itoa into a stack scratch buffer ----
    # Buffer layout: [rsp .. rsp+24) digits, [rsp+24] = '\n'.
    sub     $32, %rsp
    lea     24(%rsp), %rdi          # one past the last digit slot
    movb    $10, (%rdi)             # '\n' terminator for the line
    mov     %rax, %rcx              # rcx = value being converted
    mov     $10, %r8d               # divisor
.Litoa:
    mov     %rcx, %rax
    xor     %edx, %edx              # rdx:rax = value
    div     %r8                     # rax = value/10, rdx = value%10
    add     $48, %edx               # remainder -> ASCII ('0')
    dec     %rdi                    # digits grow downwards
    mov     %dl, (%rdi)
    mov     %rax, %rcx
    test    %rcx, %rcx
    jnz     .Litoa

    # ---- write(1, digits "\n") ----
    lea     25(%rsp), %rdx          # end = just past the newline
    sub     %rdi, %rdx              # count = end - start
    mov     %rdi, %rsi              # buf = first digit
    mov     $1, %edi                # fd = stdout
    mov     $1, %eax                # SYS_write
    syscall

    # ---- exit(0) ----
    mov     $60, %eax              # SYS_exit
    xor     %edi, %edi
    syscall
    hlt                             # not reached

    .size _start, .-_start

    .section .rodata
hello_msg:
    .ascii  "Hello from a static Linux ELF on RudyOS!\n"
    .set    hello_msg_len, . - hello_msg

pid_prefix:
    .ascii  "pid: "
    .set    pid_prefix_len, . - pid_prefix

    # Mark the stack non-executable so modern binutils does not warn.
    .section .note.GNU-stack,"",@progbits
