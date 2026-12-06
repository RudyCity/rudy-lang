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

    .bss : {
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
    . = 0x100000;
    .ramfs_arena (NOLOAD) : {
        __ramfs_arena_start = .;
        *(.ramfs_arena)
        __ramfs_arena_end = .;
    }

    /* v0.4: per-task 16 KiB kernel stacks. NOLOAD keeps 128 KiB of zeroes out
     * of the flat kernel binary; task_init() clears the arena at boot. */
    . = 0x200000;
    .task_stacks (NOLOAD) : {
        __task_stacks_start = .;
        *(.task_stacks)
        __task_stacks_end = .;
    }

    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
