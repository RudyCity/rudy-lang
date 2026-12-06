/* os/user/user.ld -- RudyOS userland image layout.
 *
 * One read+execute PT_LOAD mapped at USER_BASE (0x400000), which is where
 * RudyOS loads user code.  The ELF file header/PHDRs are intentionally NOT
 * mapped by any segment: a default `ld -Ttext=0x400000` layout emits an extra
 * header PT_LOAD at 0x3ff000, and the RudyOS loader rejects any PT_LOAD with
 * vaddr < 0x400000.  Here _start is the very first byte of the loaded image
 * (entry 0x400000) and every PT_LOAD is >= USER_BASE.
 *
 * Use:  ld -static -nostdlib -e _start -T os/user/user.ld -o app.elf app.o
 */
ENTRY(_start)

SECTIONS
{
    . = 0x400000;

    .text : {
        *(.text .text.*)
    }

    .rodata : {
        *(.rodata .rodata.*)
    }

    /DISCARD/ : {
        *(.comment)
        *(.eh_frame .eh_frame_hdr)
        *(.note.gnu.build-id)
        *(.note.gnu.property)
    }
}
