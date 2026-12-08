/* RudyOS boot stage 2.
 * - selects a 32bpp VBE linear framebuffer
 * - collects the E820 memory map
 * - grabs the BIOS 8x16 font pointer
 * - loads the kernel from disk into 0x10000
 * - builds identity page tables, enters long mode, jumps to the kernel
 * Assembled 16-bit real mode, linked at 0x8000.
 */
.code16
.section .text
.global _start

.equ BOOTINFO,   0x7800
.equ E820_BUF,   0x7000
.equ E820_CNT,   0x77F0
.equ VBE_CTRL,   0x0800
.equ VBE_MODE,   0x0A00
.equ DAP_ADDR,   0x7A00

.equ KERNEL_ADDR, 0x10000

.include "sizes2.inc"

_start:
    cli
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw $0x7C00, %sp
    sti

    /* Save the BIOS boot drive before the COM1 init below clobbers DL (the
     * stage2 kernel loader must pass the correct drive to INT13 AH=0x42). */
    movb %dl, boot_drive

    movw $msg_boot, %si
    call puts

    /* ---------------- BIOS font (8x16) ---------------- */
    movw $0x0000, %ax
    movw %ax, %es
    movw $0x1130, %ax
    movb $0x06, %bh
    int $0x10
    xorl %eax, %eax
    movw %es, %ax
    shll $4, %eax
    movzwl %bp, %ebx
    addl %ebx, %eax
    movl %eax, font_addr
    movl $16, font_rows

    /* ---------------- VBE mode selection ---------------- */
    movw $0x0000, %ax
    movw %ax, %es
    movw $VBE_CTRL, %di
    movl $0x4F00, %eax
    int $0x10
    cmpw $0x004F, %ax
    jne vbe_fail
    cmpl $0x41534556, VBE_CTRL
    jne vbe_fail

    movw $0xFFFF, best_score
    movw $0xFFFF, best_score_hi
    movw $0, best_mode

    movw 0x080E, %si
    movw 0x0810, %ax
    movw %ax, %dx          /* keep list segment in dx */
    movw %dx, %ds

mode_loop:
    movw (%si), %cx
    cmpw $0xFFFF, %cx
    je mode_done

    movw %cx, cur_mode
    movw $0x0000, %ax
    movw %ax, %es
    movw $VBE_MODE, %di
    movl $0x4F01, %eax
    int $0x10
    cmpw $0x004F, %ax
    jne mode_next

    movw %es:0x0A00, %ax
    testw $0x0001, %ax
    jz mode_next
    testw $0x0010, %ax
    jz mode_next
    testw $0x0080, %ax
    jz mode_next
    movb %es:0x0A19, %al
    cmpb $32, %al
    jne mode_next
    movb %es:0x0A1B, %al
    cmpb $6, %al
    jne mode_next

    movzwl %es:0x0A12, %eax      /* xres */
    cmpl $1920, %eax
    ja mode_next
    movzwl %es:0x0A14, %ebx      /* yres */
    cmpl $1080, %ebx
    ja mode_next
    imull %ebx, %eax             /* score = area */

    cmpl best_area, %eax
    jbe mode_next
    movl %eax, best_area

    movw cur_mode, %ax
    movw %ax, best_mode
    movzwl %es:0x0A12, %eax
    movw %ax, best_w
    movzwl %es:0x0A14, %eax
    movw %ax, best_h
    movzwl %es:0x0A10, %eax
    movw %ax, best_pitch
    movl %es:0x0A28, %eax
    movl %eax, best_addr

mode_next:
    addw $2, %si
    jmp mode_loop

mode_done:
    xorw %ax, %ax
    movw %ax, %ds
    cmpw $0, best_mode
    je vbe_fail

    movw $0x0000, %ax
    movw %ax, %es
    movw best_mode, %bx
    orw $0x4000, %bx
    movw $0x4F02, %ax
    int $0x10
    cmpw $0x004F, %ax
    jne vbe_fail

    movw $msg_vbe_ok, %si
    call puts
    jmp vbe_done

vbe_fail:
    movw $msg_vbe_fail, %si
    call puts
1:  hlt
    jmp 1b

vbe_done:
    /* ---------------- E820 memory map ---------------- */
    movw $0x0000, %ax
    movw %ax, %es
    movw $E820_BUF, %di
    xorl %ebx, %ebx
    movl $0, e820_count
e820_loop:
    movl $0xE820, %eax
    movl $0x534D4150, %edx
    movl $24, %ecx
    int $0x15
    jc e820_done
    cmpl $0x534D4150, %eax
    jne e820_done
    testl %ebx, %ebx
    jz e820_done
    addw $24, %di
    incl e820_count
    cmpl $80, e820_count
    jb e820_loop
e820_done:
    movl e820_count, %eax
    movl %eax, E820_CNT

    /* ---------------- A20 ---------------- */
    inb $0x92, %al
    orb $0x02, %al
    andb $0xFE, %al
    outb %al, $0x92

    /* ---------------- boot info ---------------- */
    movl $0x5255444F, BOOTINFO+0      /* 'RUDO' */
    movl best_addr, %eax
    movl %eax, BOOTINFO+4
    movzwl best_pitch, %eax
    movl %eax, BOOTINFO+8
    movzwl best_w, %eax
    movl %eax, BOOTINFO+12
    movzwl best_h, %eax
    movl %eax, BOOTINFO+16
    movl $32, BOOTINFO+20
    movl font_addr, %eax
    movl %eax, BOOTINFO+24
    movl font_rows, %eax
    movl %eax, BOOTINFO+28
    movl $E820_BUF, BOOTINFO+32
    movl e820_count, %eax
    movl %eax, BOOTINFO+36
    movl $0, %eax
    movzbl boot_drive, %eax
    movl %eax, BOOTINFO+40
    movl $KERNEL_SECTORS, %eax
    movl %eax, BOOTINFO+44

    /* COM1 115200 8N1, initialized late (early init caused a UART flood on
     * QEMU 8.2): from here on stage2 diagnostics are visible in the serial
     * log, which makes loader failures diagnosable. */
    movw $0x3F9, %dx
    movb $0x00, %al
    outb %al, %dx
    movw $0x3FB, %dx
    movb $0x80, %al
    outb %al, %dx
    movw $0x3F8, %dx
    movb $0x01, %al
    outb %al, %dx
    movw $0x3F9, %dx
    movb $0x00, %al
    outb %al, %dx
    movw $0x3FB, %dx
    movb $0x03, %al
    outb %al, %dx
    movw $0x3FA, %dx
    movb $0xC7, %al
    outb %al, %dx
    movw $0x3FC, %dx
    movb $0x03, %al
    outb %al, %dx

    /* ---------------- load kernel ---------------- */
    movw $msg_load, %si
    call puts

    movl $KERNEL_LBA, %ebp          /* current LBA */
    movw $0x1000, %bx               /* buffer segment paragraphs */
    movl $KERNEL_SECTORS, %edi      /* remaining sectors */

load_chunk:
    testl %edi, %edi
    jz load_done
    movl %edi, %ecx
    cmpl $32, %ecx
    jbe 1f
    movl $32, %ecx
1:
    movw %cx, chunk_count

    movw $DAP_ADDR, %si
    movb $16, 0(%si)
    movb $0,  1(%si)
    movw %cx, 2(%si)
    movw $0,  4(%si)
    movw %bx, 6(%si)
    movl %ebp, 8(%si)
    movl $0, 12(%si)

    movb $3, io_retry
load_try:
    movw $DAP_ADDR, %si
    movb $0x42, %ah
    movb boot_drive, %dl
    int $0x13
    jnc load_ok
    decb io_retry
    jz kload_err
    movb $0x00, %ah                 /* reset the drive, then retry */
    movb boot_drive, %dl
    int $0x13
    jmp load_try
load_ok:

    movl %ecx, %eax
    addl %eax, %ebp
    subl %eax, %edi
    movw chunk_count, %ax
    shll $5, %eax                   /* sectors * 32 paragraphs */
    addw %ax, %bx
    jmp load_chunk

load_done:
    movw $msg_kok, %si
    call puts

    /* ---------------- page tables ---------------- */
    xorl %eax, %eax
    movw $0x0000, %ax
    movw %ax, %es
    movw $0x1000, %di
    movl $0x1800, %ecx              /* 6 pages = 24 KiB = 6144 dwords */
    xorl %eax, %eax
    rep stosl

    movl $0x2003, 0x1000            /* PML4[0] -> PDPT */
    movl $0x3003, 0x2000
    movl $0x4003, 0x2008
    movl $0x5003, 0x2010
    movl $0x6003, 0x2018

    movw $0x3000, %di
    movl $0, %ebx
    movl $4, %ebp
2:
    movw $512, %cx
3:
    movl %ebx, %eax
    orl $0x0083, %eax
    movl %eax, %es:(%di)
    movl $0, %es:4(%di)
    addl $0x200000, %ebx
    addl $8, %edi
    decw %cx
    jnz 3b
    decl %ebp
    jnz 2b

    /* ---------------- enter protected mode ---------------- */
    lgdt gdt_desc

    movl %cr0, %eax
    orl $0x00000001, %eax
    movl %eax, %cr0

    ljmp $0x08, $pm32

.code32
pm32:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    movw %ax, %ss
    movl $0x90000, %esp

    movl %cr4, %eax
    orl $0x20, %eax
    movl %eax, %cr4

    movl $0x1000, %eax
    movl %eax, %cr3

    movl $0xC0000080, %ecx
    rdmsr
    orl $0x00000100, %eax
    wrmsr

    movl %cr0, %eax
    orl $0x80000000, %eax
    movl %eax, %cr0

    ljmp $0x18, $pm64

.code64
pm64:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    movw %ax, %ss
    movq $0x90000, %rsp

    movq $BOOTINFO, %rdi
    movq $KERNEL_ADDR, %rax
    jmp *%rax

.code16
/* ---- real mode helpers ---- */
puts:
    pushw %ax
    pushw %bx
    pushw %si
4:
    lodsb
    testb %al, %al
    jz 5f
    pushw %ax
    pushw %cx
    movw $0x1000, %cx
7:  inb $0x3FD, %al
    testb $0x20, %al
    jnz 8f
    decw %cx
    jnz 7b
8:  popw %cx
    movw $0x3F8, %dx
    popw %ax
    outb %al, %dx
    movb $0x0E, %ah
    movw $0x0007, %bx
    int $0x10
    jmp 4b
5:
    popw %si
    popw %bx
    popw %ax
    ret

kload_err:
    pushw %ax
    movw $msg_kerr, %si
    call puts
    movw $msg_errhex, %si
    call puts
    popw %ax
    movb %ah, %al
    call puthex8
    movw $msg_nl, %si
    call puts
6:  hlt
    jmp 6b

/* Hex byte to COM1: keeps the disk error code visible in the serial log. */
puthex8:
    pushw %ax
    pushw %bx
    pushw %dx
    movb %al, %bl
    shrb $4, %al
    call ph_digit
    movb %bl, %al
    andb $0x0F, %al
    call ph_digit
    popw %dx
    popw %bx
    popw %ax
    ret

ph_digit:
    cmpb $10, %al
    jb ph_num
    addb $0x57, %al
    jmp ph_out
ph_num:
    addb $0x30, %al
ph_out:
    pushw %ax
    pushw %cx
    movw $0x1000, %cx
7:  inb $0x3FD, %al
    testb $0x20, %al
    jnz 8f
    decw %cx
    jnz 7b
8:  popw %cx
    movw $0x3F8, %dx
    popw %ax
    outb %al, %dx
    ret

.align 4
gdt:
    .quad 0x0000000000000000
    .quad 0x00CF9A000000FFFF     /* 0x08: 32-bit code */
    .quad 0x00CF92000000FFFF     /* 0x10: data */
    .quad 0x00AF9A000000FFFF     /* 0x18: 64-bit code */
gdt_end:
gdt_desc:
    .word gdt_end - gdt - 1
    .long gdt

boot_drive:   .byte 0
font_addr:    .long 0
font_rows:    .long 16
best_mode:    .word 0
best_w:       .word 0
best_h:       .word 0
best_pitch:   .word 0
best_addr:    .long 0
best_area:    .long 0
best_score:   .word 0
best_score_hi:.word 0
cur_mode:     .word 0
chunk_count:  .word 0
io_retry:     .byte 0
e820_count:   .long 0

msg_boot:     .asciz "\r\nRudyOS stage2\r\n"
msg_vbe_ok:   .asciz "vbe: ok\r\n"
msg_vbe_fail: .asciz "vbe: no 32bpp mode\r\n"
msg_load:     .asciz "load: kernel\r\n"
msg_kok:      .asciz "load: ok\r\n"
msg_kerr:     .asciz "load: error\r\n"
msg_errhex:   .asciz "load: int13 ah="
msg_nl:       .asciz "\r\n"
