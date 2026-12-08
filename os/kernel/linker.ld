OUTPUT_FORMAT(elf64-x86-64)
ENTRY(kentry)

SECTIONS
{
    . = 0x10000;

    .text : {
        *(.text.entry)
        *(.text*)
    }

    .rodata : {
        *(.rodata*)
    }

    .data : {
        *(.data*)
    }

    /* Keep .bss out of the 0xA0000..0xFFFFF legacy VGA/BIOS/ROM-shadow area:
     * the kernel outgrew 0xA0000 and accesses to the tail of .bss were served
     * by VGA memory (garbage task/ramfs state). 0xC0000..0xFFFFF is ROM shadow,
     * so .bss goes to 1 MiB and the ramfs arena moves up behind it. */
    . = 0x100000;
    .bss (NOLOAD) : {
        __bss_start = .;
        *(.bss*)
        *(COMMON)
        __bss_end = .;
    }

    /* The ramfs arena is 512 KiB of zero-initialised scratch. It must not
     * live inside the low-memory kernel image: the boot stack sits at 0x90000
     * and the VGA/BIOS hole starts at 0xA0000. Place it at 1 MiB, which the
     * bootloader's 4 GiB identity map already covers. NOLOAD keeps it out of
     * the flat kernel binary. */
    . = ALIGN(16);
    . = 0x180000;
    .ramfs_arena (NOLOAD) : {
        __ramfs_arena_start = .;
        *(.ramfs_arena)
        __ramfs_arena_end = .;
    }

    /* v0.4: per-task 16 KiB kernel stacks. NOLOAD keeps 128 KiB of zeroes out
     * of the flat kernel binary; task_init() clears the arena at boot. */
    . = 0x200000;
    .kernel_data (NOLOAD) : {
        __kernel_data_start = .;
        *(.kernel_data)
        __kernel_data_end = .;
    }

    . = 0x230000;
    .task_stacks (NOLOAD) : {
        __task_stacks_start = .;
        *(.task_stacks)
        __task_stacks_end = .;
    }

    /* v0.6: VMM pages (VMCB, host-save page, I/O and MSR bitmaps, NPT tables).
     * NOLOAD keeps them out of both the flat binary and .bss: low-memory .bss
     * must stay below the 0x90000 boot stack. vmm.c clears them at use. */
    . = 0x400000;
    .vmm_arena (NOLOAD) : {
        __vmm_arena_start = .;
        *(.vmm_arena)
        __vmm_arena_end = .;
    }

    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
