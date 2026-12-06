/* Intel 82540EM (e1000) NIC driver for QEMU. */
#include "rudyos.h"

u32 pci_read32(u8 bus, u8 dev, u8 func, u8 off);
u32 pci_find(u16 vendor, u16 device);
void pci_enable(u32 loc);

#define REG_CTRL    0x0000
#define REG_STATUS  0x0008
#define REG_RCTL    0x0100
#define REG_TCTL    0x0400
#define REG_RDBAL   0x2800
#define REG_RDBAH   0x2804
#define REG_RDLEN   0x2808
#define REG_RDH     0x2810
#define REG_RDT     0x2818
#define REG_TDBAL   0x3800
#define REG_TDBAH   0x3804
#define REG_TDLEN   0x3808
#define REG_TDH     0x3810
#define REG_TDT     0x3818
#define REG_RAL     0x5400
#define REG_RAH     0x5404
#define REG_MTA     0x5200

#define CTRL_RST    0x04000000u
#define CTRL_SLU    0x00000040u
#define CTRL_ASDE   0x00000020u
#define RCTL_EN     0x00000002u
#define RCTL_SBP    0x00000004u
#define RCTL_UPE    0x00000008u
#define RCTL_MPE    0x00000010u
#define RCTL_LPE    0x00000020u
#define RCTL_BAM    0x00008000u
#define RCTL_SECRC  0x04000000u
#define TCTL_EN     0x00000002u
#define TCTL_PSP    0x00000008u
#define TCTL_CT     0x00000100u
#define TCTL_COLD   0x00040000u

#define RX_COUNT 32
#define TX_COUNT 32
#define BUF_SIZE 2048

typedef struct {
    u64 addr;
    u16 length;
    u16 csum;
    u8  status;
    u8  errors;
    u16 special;
} __attribute__((packed)) RxDesc;

typedef struct {
    u64 addr;
    u16 length;
    u8  cso;
    u8  cmd;
    u8  status;
    u8  css;
    u16 special;
} __attribute__((packed)) TxDesc;

static volatile u32 *regs = NULL;
static u8 mac[6];
static int have_nic = 0;

static RxDesc rx_ring[RX_COUNT] __attribute__((aligned(16)));
static TxDesc tx_ring[TX_COUNT] __attribute__((aligned(16)));
static u8 rx_buffers[RX_COUNT][BUF_SIZE] __attribute__((aligned(16)));
static u8 tx_buffers[TX_COUNT][BUF_SIZE] __attribute__((aligned(16)));
static u32 rx_cur = 0;
static u32 tx_cur = 0;

static inline void mmio_write(u32 off, u32 val)
{
    regs[off / 4] = val;
    __asm__ volatile("mfence" ::: "memory");
}

static inline u32 mmio_read(u32 off)
{
    u32 v = regs[off / 4];
    __asm__ volatile("mfence" ::: "memory");
    return v;
}

void e1000_get_mac(u8 out[6])
{
    memcpy(out, mac, 6);
}

int e1000_present(void) { return have_nic; }

int e1000_init(void)
{
    u32 loc = pci_find(0x8086, 0x100E);
    if (loc == 0xFFFFFFFFu) return 0;

    pci_enable(loc);
    u32 bar0 = pci_read32((u8)((loc >> 16) & 0xFF), (u8)((loc >> 8) & 0xFF),
                          (u8)(loc & 0xFF), 0x10);
    u32 mmio = bar0 & ~0xFu;
    if (!mmio) return 0;
    regs = (volatile u32 *)(usize)mmio;

    /* reset */
    mmio_write(REG_CTRL, CTRL_RST);
    int i;
    for (i = 0; i < 1000; i++) {
        if (!(mmio_read(REG_CTRL) & CTRL_RST)) break;
        timer_sleep_ms(1);
    }
    mmio_write(REG_CTRL, CTRL_SLU | CTRL_ASDE);

    /* clear multicast table */
    for (i = 0; i < 128; i++) mmio_write(REG_MTA + (u32)i * 4, 0);

    u32 ral = mmio_read(REG_RAL);
    u32 rah = mmio_read(REG_RAH);
    mac[0] = (u8)(ral & 0xFF);
    mac[1] = (u8)((ral >> 8) & 0xFF);
    mac[2] = (u8)((ral >> 16) & 0xFF);
    mac[3] = (u8)((ral >> 24) & 0xFF);
    mac[4] = (u8)(rah & 0xFF);
    mac[5] = (u8)((rah >> 8) & 0xFF);

    /* receive ring */
    for (i = 0; i < RX_COUNT; i++) {
        rx_ring[i].addr = (u64)(usize)rx_buffers[i];
        rx_ring[i].status = 0;
    }
    mmio_write(REG_RDBAL, (u32)(usize)rx_ring);
    mmio_write(REG_RDBAH, 0);
    mmio_write(REG_RDLEN, RX_COUNT * 16);
    mmio_write(REG_RDH, 0);
    mmio_write(REG_RDT, RX_COUNT - 1);
    mmio_write(REG_RCTL, RCTL_EN | RCTL_SBP | RCTL_UPE | RCTL_BAM |
                         RCTL_SECRC | RCTL_LPE);
    rx_cur = 0;

    /* transmit ring */
    for (i = 0; i < TX_COUNT; i++) {
        tx_ring[i].addr = (u64)(usize)tx_buffers[i];
        tx_ring[i].status = 0;
    }
    mmio_write(REG_TDBAL, (u32)(usize)tx_ring);
    mmio_write(REG_TDBAH, 0);
    mmio_write(REG_TDLEN, TX_COUNT * 16);
    mmio_write(REG_TDH, 0);
    mmio_write(REG_TDT, 0);
    mmio_write(REG_TCTL, TCTL_EN | TCTL_PSP | (0x10u << 4) | (0x40u << 12));

    have_nic = 1;
    return 1;
}

int e1000_send(const void *data, u32 len)
{
    if (!have_nic || len > BUF_SIZE) return -1;
    u32 idx = tx_cur;
    memcpy(tx_buffers[idx], data, len);
    tx_ring[idx].length = (u16)len;
    tx_ring[idx].cso = 0;
    tx_ring[idx].cmd = 0x0B; /* EOP | IFCS | RS */
    tx_ring[idx].status = 0;
    tx_ring[idx].css = 0;
    tx_ring[idx].special = 0;
    __asm__ volatile("mfence" ::: "memory");

    mmio_write(REG_TDT, (idx + 1) % TX_COUNT);
    tx_cur = (idx + 1) % TX_COUNT;

    int spin = 100000;
    while (!(tx_ring[idx].status & 0x01) && spin-- > 0) {
        __asm__ volatile("pause");
    }
    return 0;
}

/* Returns frame length and copies it into out, or -1 when the ring is empty. */
int e1000_receive(void *out, u32 max)
{
    if (!have_nic) return -1;
    RxDesc *d = &rx_ring[rx_cur];
    if (!(d->status & 0x01)) return -1;
    u32 len = d->length;
    if (len > max) len = max;
    memcpy(out, (void *)(usize)d->addr, len);
    d->status = 0;
    mmio_write(REG_RDT, rx_cur);
    rx_cur = (rx_cur + 1) % RX_COUNT;
    return (int)len;
}
