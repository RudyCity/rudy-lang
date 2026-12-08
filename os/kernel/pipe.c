/* RudyOS v0.4 kernel pipes (see pipe.h). */
#include "rudyos.h"
#include "task.h"
#include "pipe.h"

typedef struct {
    u8  used;
    u8  readers;
    u8  writers;
    u16 head;               /* read position */
    u16 len;                /* bytes currently buffered */
    u8  buf[PIPE_BUF_SIZE];
} Pipe;

static Pipe g_pipes[MAX_PIPES];

void pipe_ref(int id, int write_end)
{
    if (id < 0 || id >= MAX_PIPES) return;
    if (!g_pipes[id].used) return;
    if (write_end) {
        if (g_pipes[id].writers < 255) g_pipes[id].writers++;
    } else {
        if (g_pipes[id].readers < 255) g_pipes[id].readers++;
    }
}

u32 pipe_buffered(int id)
{
    if (id < 0 || id >= MAX_PIPES || !g_pipes[id].used) return 0;
    return g_pipes[id].len;
}

int pipe_writers(int id)
{
    if (id < 0 || id >= MAX_PIPES || !g_pipes[id].used) return 0;
    return g_pipes[id].writers;
}

int pipe_alloc(void)
{
    int i;
    for (i = 0; i < MAX_PIPES; i++) {
        if (g_pipes[i].used) continue;
        g_pipes[i].used = 1;
        g_pipes[i].readers = 1;
        g_pipes[i].writers = 1;
        g_pipes[i].head = 0;
        g_pipes[i].len = 0;
        return i;
    }
    return -1;
}

void pipe_close_end(int id, int write_end)
{
    Pipe *p;
    if (id < 0 || id >= MAX_PIPES) return;
    p = &g_pipes[id];
    if (!p->used) return;
    if (write_end) {
        if (p->writers) p->writers--;
    } else {
        if (p->readers) p->readers--;
    }
    /* Wake everyone: readers see EOF, blocked writers see EPIPE. */
    task_wake_pipe(id, WAIT_PIPE_READ);
    task_wake_pipe(id, WAIT_PIPE_WRITE);
    if (p->readers == 0 && p->writers == 0) {
        p->used = 0;
        p->head = 0;
        p->len = 0;
    }
}

int pipe_read_fd(int id, void *dst, u32 len)
{
    Pipe *p;
    u8 *out = (u8 *)dst;
    u32 done = 0;

    if (id < 0 || id >= MAX_PIPES) return -(i32)9;   /* EBADF */
    p = &g_pipes[id];
    if (!p->used) return -(i32)9;

    while (done < len) {
        u32 take, first;
        if (p->len == 0) {
            if (p->writers == 0) break;               /* EOF */
            task_block(WAIT_PIPE_READ, id);
            if (!p->used) return -(i32)9;
            continue;
        }
        take = (u32)p->len;
        if (take > len - done) take = len - done;
        first = (u32)PIPE_BUF_SIZE - p->head;
        if (first > take) first = take;
        memcpy(out + done, p->buf + p->head, first);
        if (take > first) memcpy(out + done + first, p->buf, take - first);
        p->head = (u16)((p->head + take) % PIPE_BUF_SIZE);
        p->len = (u16)(p->len - take);
        done += take;
        task_wake_pipe(id, WAIT_PIPE_WRITE);
        if (done < len && p->len == 0 && p->writers == 0) break;
        /* keep draining available data in this slice; only block when empty */
        if (done < len && p->len == 0 && p->writers != 0) break;
    }
    return (int)done;
}

int pipe_write_fd(int id, const void *src, u32 len)
{
    Pipe *p;
    const u8 *in = (const u8 *)src;
    u32 done = 0;

    if (id < 0 || id >= MAX_PIPES) return -(i32)9;   /* EBADF */
    p = &g_pipes[id];
    if (!p->used) return -(i32)9;

    while (done < len) {
        u32 space, take, tail;
        if (p->readers == 0) return -(i32)32;         /* EPIPE */
        space = (u32)PIPE_BUF_SIZE - p->len;
        if (space == 0) {
            task_block(WAIT_PIPE_WRITE, id);
            if (!p->used) return -(i32)9;
            continue;
        }
        take = len - done;
        if (take > space) take = space;
        tail = (u32)((p->head + p->len) % PIPE_BUF_SIZE);
        {
            u32 first = (u32)PIPE_BUF_SIZE - tail;
            if (first > take) first = take;
            memcpy(p->buf + tail, in + done, first);
            if (take > first) memcpy(p->buf, in + done + first, take - first);
        }
        p->len = (u16)(p->len + take);
        done += take;
        task_wake_pipe(id, WAIT_PIPE_READ);
    }
    return (int)done;
}
