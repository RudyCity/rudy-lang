/*
 * Temp-file plumbing shared by the model-parser libFuzzer harnesses.
 *
 * convertGgufToRmdl(), rmdlLoadModel(), rmdlLoadModelMmap(),
 * rmdlLoraLoad() and onnxImportFile() all take a *path*, not a byte
 * buffer, so every parser harness has to materialise the fuzzer's
 * input on disk first. This header is the one place that does it.
 *
 * Contract (see fuzz/README.md, "Model-parser harnesses"):
 *   - mkstemp() creates the file: O_CREAT|O_EXCL semantics, 0600,
 *     an unpredictable name, and a symlink at the path can never be
 *     followed (the O_EXCL create fails instead).
 *   - The caller always unlinks it again through rudyFuzzUnlink(),
 *     including on every error path inside the harness.
 *   - The harness itself never allocates from the input size; the
 *     only heap the fuzzer input can drive is the parser's own.
 *
 * The writes are looped: write(2) is allowed to return a short count,
 * and a single-shot write would silently produce a truncated file.
 *
 * These helpers are POSIX-only on purpose - fuzz/build.sh is a POSIX
 * shell script and CI builds these harnesses on Linux with Clang.
 */
#ifndef RUDY_FUZZ_TEMPFILE_H
#define RUDY_FUZZ_TEMPFILE_H

#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Hard ceiling on one input. The parsers size heap tables from header
 * counts, so an unbounded input only slows the run down; anything
 * above 1 MiB is already far larger than a real hostile model header
 * and the interesting mutations live in the first few hundred bytes.
 * libFuzzer's own -max_len is the second line of defence. */
#define RUDY_FUZZ_MAX_INPUT (1024u * 1024u)

/* Path buffers: long enough for a normal TMPDIR. A too-long path makes
 * snprintf() fail below and the harness skips the input, so an
 * unusual TMPDIR degrades to "no runs", never to a truncated name. */
#define RUDY_FUZZ_PATH_MAX 512

/* Build "<TMPDIR or /tmp>/rudyfuzz-XXXXXX" into `out`. Returns 0 on
 * success, -1 if the template does not fit. */
static int rudyFuzzTemplate(char* out, size_t cap) {
    const char* dir = getenv("TMPDIR");
    if (dir == NULL || dir[0] == '\0') {
        dir = "/tmp";
    }
    int n = snprintf(out, cap, "%s/rudyfuzz-XXXXXX", dir);
    if (n < 0 || (size_t)n >= cap) {
        out[0] = '\0';
        return -1;
    }
    return 0;
}

/* Create a uniquely named empty temp file, hand its path to the caller
 * and close the descriptor. The parser opens the path itself (usually
 * with fopen(path, "wb")), which truncates the placeholder. */
static int rudyFuzzMakeTempPath(char* pathOut, size_t cap) {
    if (pathOut == NULL || cap == 0) {
        return -1;
    }
    pathOut[0] = '\0';
    if (rudyFuzzTemplate(pathOut, cap) != 0) {
        return -1;
    }
    int fd = mkstemp(pathOut); /* O_RDWR|O_CREAT|O_EXCL, mode 0600 */
    if (fd < 0) {
        pathOut[0] = '\0';
        return -1;
    }
    if (close(fd) != 0) {
        unlink(pathOut);
        pathOut[0] = '\0';
        return -1;
    }
    return 0;
}

/* Write `data` (the fuzzer's bytes) to a fresh temp file and return its
 * path. Returns 0 on success; on failure `pathOut[0]` is '\0' and the
 * harness returns without calling the parser. */
static int rudyFuzzWriteInput(const uint8_t* data, size_t size, char* pathOut, size_t cap) {
    if (pathOut == NULL || cap == 0) {
        return -1;
    }
    pathOut[0] = '\0';
    if (data == NULL || size == 0 || size > RUDY_FUZZ_MAX_INPUT) {
        return -1;
    }
    if (rudyFuzzTemplate(pathOut, cap) != 0) {
        return -1;
    }
    int fd = mkstemp(pathOut);
    if (fd < 0) {
        pathOut[0] = '\0';
        return -1;
    }
    size_t off = 0;
    while (off < size) {
        ssize_t written = write(fd, data + off, size - off);
        if (written <= 0) {
            close(fd);
            unlink(pathOut);
            pathOut[0] = '\0';
            return -1;
        }
        off += (size_t)written;
    }
    if (close(fd) != 0) {
        unlink(pathOut);
        pathOut[0] = '\0';
        return -1;
    }
    return 0;
}

/* Idempotent unlink: an empty path is skipped, so the same helper can
 * be used for the optional output file of the converting harnesses. */
static void rudyFuzzUnlink(char* path) {
    if (path != NULL && path[0] != '\0') {
        unlink(path);
        path[0] = '\0';
    }
}

#endif /* RUDY_FUZZ_TEMPFILE_H */
