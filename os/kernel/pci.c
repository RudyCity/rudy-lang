/* PCI configuration space access and device discovery. */
#include "rudyos.h"

u32 inl(u16 port);
void outl(u16 port, u32 val);

u32 pci_read32(u8 bus, u8 dev, u8 func, u8 off)
{
    u32 addr = 0x80000000u | ((u32)bus << 16) | ((u32)dev << 11) |
               ((u32)func << 8) | (off & 0xFC);
    outl(0xCF8, addr);
    return inl(0xCFC);
}

void pci_write32(u8 bus, u8 dev, u8 func, u8 off, u32 val)
{
    u32 addr = 0x80000000u | ((u32)bus << 16) | ((u32)dev << 11) |
               ((u32)func << 8) | (off & 0xFC);
    outl(0xCF8, addr);
    outl(0xCFC, val);
}

/* Find a device by vendor/device id, return bus<<16|dev<<8|func or -1. */
u32 pci_find(u16 vendor, u16 device)
{
    u8 bus, dev, func;
    for (bus = 0; bus < 8; bus++) {
        for (dev = 0; dev < 32; dev++) {
            for (func = 0; func < 8; func++) {
                u32 id = pci_read32(bus, dev, func, 0);
                if ((u16)(id & 0xFFFF) == 0xFFFF) {
                    if (func == 0) break;   /* empty slot, next device */
                    continue;
                }
                if ((u16)(id & 0xFFFF) != vendor) continue;
                if ((u16)((id >> 16) & 0xFFFF) != device) continue;
                return ((u32)bus << 16) | ((u32)dev << 8) | (u32)func;
            }
        }
    }
    return 0xFFFFFFFFu;
}

/* Enable memory space, I/O space and bus mastering for a device. */
void pci_enable(u32 loc)
{
    u8 bus = (u8)((loc >> 16) & 0xFF);
    u8 dev = (u8)((loc >> 8) & 0xFF);
    u8 func = (u8)(loc & 0xFF);
    u32 cmd = pci_read32(bus, dev, func, 0x04);
    cmd |= 0x7; /* IO | MEM | BUS MASTER */
    pci_write32(bus, dev, func, 0x04, cmd);
}
