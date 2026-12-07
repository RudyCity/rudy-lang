/* RudyOS v0.4 writable-disk proof: one reserved sector after the ext2 volume.
 *
 * The build reserves FS_SCRATCH_SECTORS sectors right after the ext2 volume
 * and pads the image so those sectors exist. Every boot reads the sector,
 * prints whether a previous boot's write survived, then writes an incremented
 * counter back with an ATA WRITE SECTORS + FLUSH CACHE. That makes the write
 * path (and the persistence it implies) observable in the serial log: two
 * boots of the same disk image print "scratch persisted across boot".
 */
#include "rudyos.h"
#include "fs_image.h"

#define SCRATCH_MAGIC 0x59445552u   /* "RUDY" on disk (little-endian) */

void disk_scratch_demo(void)
{
#if FS_SCRATCH_LBA
    static u8 sec[512];
    u32 magic, boot, seen, next;

    if (ata_read_sectors(FS_SCRATCH_LBA, 1, sec) != 0) {
        kprintf("disk        : scratch read failed (LBA %u)\n",
                (unsigned)FS_SCRATCH_LBA);
        return;
    }
    memcpy(&magic, sec + 0, 4);
    memcpy(&boot, sec + 4, 4);
    memcpy(&seen, sec + 8, 4);
    if (magic == SCRATCH_MAGIC) {
        kprintf("disk        : scratch persisted across boot: counter %u, seen %u boots\n",
                (unsigned)boot, (unsigned)seen);
        next = boot + 1;
    } else {
        kprintf("disk        : scratch sector blank; initialising\n");
        next = 1;
        seen = 0;
    }
    memset(sec, 0, sizeof(sec));
    magic = SCRATCH_MAGIC;
    seen = seen + 1;
    memcpy(sec + 0, &magic, 4);
    memcpy(sec + 4, &next, 4);
    memcpy(sec + 8, &seen, 4);
    if (ata_write_sectors(FS_SCRATCH_LBA, 1, sec) == 0) {
        kprintf("disk        : wrote scratch LBA %u, write+flush OK (counter %u)\n",
                (unsigned)FS_SCRATCH_LBA, (unsigned)next);
    } else {
        kprintf("disk        : scratch write FAILED\n");
    }
#endif
}
