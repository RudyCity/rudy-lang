/* PS/2 keyboard driver (scan code set 1). */
#include "rudyos.h"

u8 inb(u16 port);

#define BUF_SIZE 256

static volatile char buf[BUF_SIZE];
static volatile int head = 0, tail = 0;
static int shift = 0;
static int ctrl = 0;
static int caps = 0;

static const char map_lower[128] = {
    0, 27, '1', '2', '3', '4', '5', '6', '7', '8', '9', '0', '-', '=', '\b',
    '\t', 'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '[', ']', '\n',
    0, 'a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';', '\'', '`', 0, '\\',
    'z', 'x', 'c', 'v', 'b', 'n', 'm', ',', '.', '/', 0, '*', 0, ' ',
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    '7', '8', '9', '-', '4', '5', '6', '+', '1', '2', '3', '0', '.', 0, 0, 0
};
static const char map_upper[128] = {
    0, 27, '!', '@', '#', '$', '%', '^', '&', '*', '(', ')', '_', '+', '\b',
    '\t', 'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '{', '}', '\n',
    0, 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L', ':', '"', '~', 0, '|',
    'Z', 'X', 'C', 'V', 'B', 'N', 'M', '<', '>', '?', 0, '*', 0, ' ',
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    '7', '8', '9', '-', '4', '5', '6', '+', '1', '2', '3', '0', '.', 0, 0, 0
};

void kbd_push(char c)
{
    int next = (head + 1) % BUF_SIZE;
    if (next == tail) return;
    buf[head] = c;
    head = next;
}

int kbd_getchar(void)
{
    if (tail == head) return -1;
    char c = buf[tail];
    tail = (tail + 1) % BUF_SIZE;
    return (int)(u8)c;
}

void kbd_irq(void)
{
    u8 sc = inb(0x60);
    if (sc == 0x2A || sc == 0x36) { shift = 1; return; }
    if (sc == 0xAA || sc == 0xB6) { shift = 0; return; }
    if (sc == 0x1D) { ctrl = 1; return; }
    if (sc == 0x9D) { ctrl = 0; return; }
    if (sc == 0x3A) { caps = !caps; return; }
    if (sc & 0x80) return;

    char c = map_lower[sc];
    if (shift) c = map_upper[sc];
    if (caps && c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    if (ctrl && (c == 'l' || c == 'L')) { kbd_push(0x0C); return; }
    if (c) kbd_push(c);
}

void kbd_init(void)
{
    while (inb(0x64) & 0x01) inb(0x60);
}
