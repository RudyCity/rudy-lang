/* os/user/app.ld -- layout for musl-static test applications on RudyOS.
 *
 * Produces two PT_LOAD segments, both at or above USER_BASE (0x400000):
 *   text: ELF header + PHDRs + .text/.rodata (R+X)
 *   data: .data/.bss/.tdata/.tbss     (R+W)
 * The RudyOS loader zeroes each segment's bss tail, so .bss lives at the end of
 * the data segment.
 */
ENTRY(_start)

PHDRS
{
    text PT_LOAD FILEHDR PHDRS FLAGS(5);
    data PT_LOAD FLAGS(6);
}

SECTIONS
{
    . = 0x400000 + SIZEOF_HEADERS;

    .text : {
        *(.text .text.*)
        *(.init)
        *(.fini)
        *(.plt .plt.*)
    } :text

    .rodata : {
        *(.rodata .rodata.*)
        *(.preinit_array .init_array .fini_array)
    } :text

    . = ALIGN(0x1000);

    .data : {
        *(.data .data.*)
        *(.got .got.*)
    } :data

    .bss : {
        *(.bss .bss.*)
        *(COMMON)
    } :data

    .tdata : {
        *(.tdata .tdata.*)
    } :data

    .tbss : {
        *(.tbss .tbss.*)
    } :data

    /DISCARD/ : {
        *(.comment)
        *(.eh_frame .eh_frame_hdr)
        *(.note.gnu.build-id)
        *(.note.gnu.property)
    }
}
