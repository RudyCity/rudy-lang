/* RudyOS boot sector (stage 1).
 * Loads stage 2 from LBA 1 into 0x0000:0x8000 and jumps to it.
 * Assembled as 16-bit real mode, linked at 0x7C00.
 */
.code16
.section .text
.global _start

.equ STAGE2_LBA, 1
.equ STAGE2_SEG, 0x0800
.equ DAP_ADDR,   0x0500

.include "sizes1.inc"

_start:
    cli
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw $0x7C00, %sp
    sti

    movb %dl, boot_drive

    /* read Stage 2 */
    movw $STAGE2_SEG, %ax
    movw %ax, %es
    xorw %bx, %bx
    movl $STAGE2_LBA, %esi
    movw $STAGE2_SECTORS, %cx

read_loop:
    testw %cx, %cx
    jz loaded

    /* build DAP at 0x0500 */
    movw $DAP_ADDR, %di
    movb $16, 0(%di)
    movb $0,  1(%di)
    movw $1,  2(%di)
    movw %bx, 4(%di)
    movw %es, 6(%di)
    movl %esi, 8(%di)
    movl $0, 12(%di)

    pushw %cx
    pushw %si
    pushw %bx
    pushw %es
    movw $DAP_ADDR, %si
    movb $0x42, %ah
    movb boot_drive, %dl
    int $0x13
    popw %es
    popw %bx
    popw %si
    popw %cx
    jc read_error

    incw %si
    addw $512, %bx
    decw %cx
    jmp read_loop

loaded:
    movb boot_drive, %dl
    ljmp $STAGE2_SEG, $0x0000

read_error:
    movw $msg_err, %si
    call puts
1:  hlt
    jmp 1b

/* print NUL-terminated string at DS:SI via BIOS teletype */
puts:
    pushw %ax
    pushw %bx
    pushw %si
2:
    lodsb
    testb %al, %al
    jz 3f
    movb $0x0E, %ah
    movw $0x0007, %bx
    int $0x10
    jmp 2b
3:
    popw %si
    popw %bx
    popw %ax
    ret

boot_drive:
    .byte 0
msg_err:
    .asciz "RudyOS: disk read error\r\n"

.org 510
.word 0xAA55
