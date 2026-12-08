/* Kernel pipes for v0.4: small ring buffers with cooperative blocking.
 * A pipe is single-buffered (4 KiB); readers block when empty, writers block
 * when full; closing the last writer gives readers EOF, closing readers makes
 * writes fail with EPIPE. All state is static, protected by the cooperative
 * single-CPU scheduler (no locks needed: a task only switches at a block). */
#ifndef PIPE_H
#define PIPE_H

#include "rudyos.h"

#define MAX_PIPES      8
#define PIPE_BUF_SIZE  4096

int  pipe_alloc(void);
void pipe_ref(int id, int write_end);   /* extra reference from dup/fork */                    /* pipe id, or -1 when out of pipes */
void pipe_close_end(int id, int write_end);
int  pipe_read_fd(int id, void *dst, u32 len);
u32  pipe_buffered(int id);
int  pipe_writers(int id);   /* bytes, 0 = EOF, <0 errno */
int  pipe_write_fd(int id, const void *src, u32 len); /* bytes, <0 errno */

#endif
