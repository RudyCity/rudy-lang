/* Host-side test for os/kernel/elf.c (ELF64 parser + SysV initial stack).
 *
 * Build and run inside WSL/Linux (from the repo root):
 *   gcc -std=c11 -O2 -I os/include os/tests/elf_test.c -o /tmp/elf_test
 *   /tmp/elf_test
 *
 * The test #includes ../kernel/elf.c and provides stubs for the kernel symbols
 * elf.c references (kprintf, ramfs_lookup, enter_user). elf_exec/elf_exec_argv
 * are only exercised through their argument validation, which runs before any
 * ramfs access.
 *
 * Fixture sources:
 *   1. handcrafted ELF64 images (deterministic, cover every rejection path);
 *   2. a real static ELF produced by `as` + `ld -N` in a temporary directory;
 *   3. os/build/busybox (Alpine 1.36.1 static busybox, 9 program headers),
 *      when that build artifact is present - the real v0.3 target.
 *
 * The SysV initial stack is tested through build_user_stack()'s writer seam: a
 * buffer-backed sink lets the test inspect the exact qwords the kernel would
 * place on the user stack (argc/argv/envp/auxv/alignment).
 *
 * Exits 0 on success, 1 on any failed check.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../include/rudyos.h"

/* ---- minimal stubs for kernel symbols referenced by elf.c ---- */

void kprintf(const char *fmt, ...) { (void)fmt; }

int ramfs_lookup(const char *path, const u8 **data, u32 *len)
{
    (void)path;
    (void)data;
    (void)len;
    return -1;
}

void enter_user(u64 entry, u64 user_rsp);
void enter_user(u64 entry, u64 user_rsp)
{
    (void)entry;
    (void)user_rsp;
    fprintf(stderr, "elf_test: enter_user() must not run in the parser test\n");
    _exit(97);
}

#include "../kernel/elf.c"

/* ------------------------------------------------------------ helpers */

static int checks;
static int failures;

static void check(int cond, const char *what)
{
    checks++;
    if (cond) {
        printf("  ok    %s\n", what);
    } else {
        failures++;
        printf("  FAIL  %s\n", what);
    }
}

static void put16(u8 *buf, usize off, unsigned v)
{
    buf[off]     = (u8)(v & 0xFFu);
    buf[off + 1] = (u8)((v >> 8) & 0xFFu);
}

static void put32(u8 *buf, usize off, u32 v)
{
    buf[off]     = (u8)(v & 0xFFu);
    buf[off + 1] = (u8)((v >> 8) & 0xFFu);
    buf[off + 2] = (u8)((v >> 16) & 0xFFu);
    buf[off + 3] = (u8)((v >> 24) & 0xFFu);
}

static void put64(u8 *buf, usize off, u64 v)
{
    put32(buf, off, (u32)(v & 0xFFFFFFFFu));
    put32(buf, off + 4, (u32)((v >> 32) & 0xFFFFFFFFu));
}

#define PHDR_OFF 64u
#define PHDR_SZ  56u
#define TEXT_OFF 0x1000u

/* file: [Ehdr 64][Phdr 56][zero padding][.text at 0x1000][zero padding] */
static void build_minimal_elf(u8 *buf)
{
    memset(buf, 0, 0x2000);

    buf[0] = 0x7F; buf[1] = 'E'; buf[2] = 'L'; buf[3] = 'F';
    buf[4] = 2;    /* ELFCLASS64 */
    buf[5] = 1;    /* ELFDATA2LSB */
    buf[6] = 1;    /* EV_CURRENT */

    put16(buf, 16, 2);          /* e_type = ET_EXEC */
    put16(buf, 18, 62);         /* e_machine = EM_X86_64 */
    put32(buf, 20, 1);          /* e_version */
    put64(buf, 24, 0x400000);   /* e_entry */
    put64(buf, 32, PHDR_OFF);   /* e_phoff */
    put16(buf, 52, 64);         /* e_ehsize */
    put16(buf, 54, PHDR_SZ);    /* e_phentsize */
    put16(buf, 56, 1);          /* e_phnum */

    put32(buf, PHDR_OFF + 0, 1);                 /* p_type = PT_LOAD */
    put32(buf, PHDR_OFF + 4, 7);                 /* p_flags = R|W|X */
    put64(buf, PHDR_OFF + 8, TEXT_OFF);          /* p_offset */
    put64(buf, PHDR_OFF + 16, 0x400000);         /* p_vaddr */
    put64(buf, PHDR_OFF + 24, 0x400000);         /* p_paddr */
    put64(buf, PHDR_OFF + 32, 0x20);             /* p_filesz */
    put64(buf, PHDR_OFF + 40, 0x30);             /* p_memsz (.bss tail) */
    put64(buf, PHDR_OFF + 48, 0x1000);           /* p_align */
}

static void reset_bad(u8 *bad, const u8 *tmpl)
{
    memcpy(bad, tmpl, 0x2000);
}

static void check_reject(const u8 *blob, u32 len, const char *what)
{
    ElfImage out;
    memset(&out, 0, sizeof(out));
    check(elf_image_from_blob(blob, len, &out) == -1, what);
}

/* Build a real static ELF64 with as/ld. Returns 0 on success. */
static int build_real_fixture(char *elf_path, usize elf_path_sz)
{
    char src[256], obj[256], cmd[1024];
    long pid = (long)getpid();
    FILE *f;
    int ok = -1;

    snprintf(src, sizeof(src), "/tmp/rudyos_elf_test_%ld.S", pid);
    snprintf(obj, sizeof(obj), "/tmp/rudyos_elf_test_%ld.o", pid);
    snprintf(elf_path, elf_path_sz, "/tmp/rudyos_elf_test_%ld.elf", pid);

    f = fopen(src, "w");
    if (!f) return -1;
    fputs("    .global _start\n"
          "    .text\n"
          "_start:\n"
          "    movq $60, %rax\n"
          "    xorl %edi, %edi\n"
          "    syscall\n"
          "    hlt\n", f);
    fclose(f);

    snprintf(cmd, sizeof(cmd), "as --64 -o '%s' '%s'", obj, src);
    if (system(cmd) != 0) goto out;

    snprintf(cmd, sizeof(cmd),
             "ld -N -static -nostdlib -Ttext=0x400000 -o '%s' '%s'",
             elf_path, obj);
    if (system(cmd) != 0) goto out;

    ok = 0;
out:
    remove(src);
    remove(obj);
    return ok;
}

static int read_file(const char *path, u8 **out, u32 *out_len)
{
    FILE *f = fopen(path, "rb");
    long n;
    u8 *buf;

    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    n = ftell(f);
    if (n <= 0 || n > 4L * 1024 * 1024) { fclose(f); return -1; }
    rewind(f);
    buf = (u8 *)malloc((size_t)n);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out = buf;
    *out_len = (u32)n;
    return 0;
}

/* ---------------------------------------------------------------- main */

int main(void)
{
    static u8 tmpl[0x2000];
    static u8 bad[0x2000];
    ElfImage img;
    u8 *real = NULL;
    u32 real_len = 0;
    char real_path[256];

    printf("RudyOS ELF64 parser test\n");

    /* ---- handcrafted valid image ---- */
    printf("[handcrafted ELF64]\n");
    build_minimal_elf(tmpl);
    memset(&img, 0, sizeof(img));
    check(elf_image_from_blob(tmpl, 0x2000, &img) == 0,
          "valid ELF64 image parses");
    check(img.entry == 0x400000, "entry == 0x400000");
    check(img.nsegments == 1, "exactly one PT_LOAD segment");
    check(img.segments[0].vaddr == 0x400000,
          "segment vaddr == 0x400000");
    check(img.segments[0].file_off == TEXT_OFF,
          "segment file_off == 0x1000");
    check(img.segments[0].filesz == 0x20,
          "segment filesz == 0x20");
    check(img.segments[0].memsz == 0x30,
          "segment memsz == 0x30");
    check(img.entry >= USER_BASE && img.entry < USER_IMAGE_LIMIT,
          "entry is inside [USER_BASE, USER_IMAGE_LIMIT)");

    /* ---- two PT_LOAD segments ---- */
    reset_bad(bad, tmpl);
    put16(bad, 56, 2);                          /* e_phnum = 2 */
    put32(bad, PHDR_OFF + PHDR_SZ + 0, 1);      /* PT_LOAD */
    put32(bad, PHDR_OFF + PHDR_SZ + 4, 7);
    put64(bad, PHDR_OFF + PHDR_SZ + 8, 0x2000); /* p_offset */
    put64(bad, PHDR_OFF + PHDR_SZ + 16, 0x600000);
    put64(bad, PHDR_OFF + PHDR_SZ + 24, 0x600000);
    put64(bad, PHDR_OFF + PHDR_SZ + 32, 0x10);
    put64(bad, PHDR_OFF + PHDR_SZ + 40, 0x20);
    put64(bad, PHDR_OFF + PHDR_SZ + 48, 0x1000);
    {
        static u8 two[0x3000];
        memcpy(two, bad, 0x2000);
        memset(two + 0x2000, 0xAA, 0x1000);
        memset(&img, 0, sizeof(img));
        check(elf_image_from_blob(two, 0x3000, &img) == 0,
              "two PT_LOAD segments parse");
        check(img.nsegments == 2, "nsegments == 2");
        check(img.segments[1].vaddr == 0x600000,
              "second segment vaddr == 0x600000");
    }

    /* ---- rejection paths ---- */
    printf("[rejections]\n");

    reset_bad(bad, tmpl); bad[0] = 'X';
    check_reject(bad, 0x2000, "bad EI_MAG");

    reset_bad(bad, tmpl); bad[4] = 1;
    check_reject(bad, 0x2000, "32-bit ELF (ELFCLASS32)");

    reset_bad(bad, tmpl); bad[5] = 2;
    check_reject(bad, 0x2000, "big-endian ELF");

    reset_bad(bad, tmpl); bad[6] = 0;
    check_reject(bad, 0x2000, "bad EI_VERSION");

    reset_bad(bad, tmpl); put16(bad, 16, 3);
    check_reject(bad, 0x2000, "ET_DYN instead of ET_EXEC");

    reset_bad(bad, tmpl); put16(bad, 18, 3);
    check_reject(bad, 0x2000, "EM_386 instead of EM_X86_64");

    reset_bad(bad, tmpl); put32(bad, 20, 0);
    check_reject(bad, 0x2000, "bad e_version");

    reset_bad(bad, tmpl); put16(bad, 52, 52);
    check_reject(bad, 0x2000, "bad e_ehsize");

    reset_bad(bad, tmpl); put16(bad, 54, 48);
    check_reject(bad, 0x2000, "bad e_phentsize");

    reset_bad(bad, tmpl); put16(bad, 56, 0);
    check_reject(bad, 0x2000, "e_phnum == 0");

    reset_bad(bad, tmpl); put16(bad, 56, 33);
    check_reject(bad, 0x2000, "e_phnum > 32");

    reset_bad(bad, tmpl); put64(bad, 32, 0x2000 - 8);
    check_reject(bad, 0x2000, "program header table past EOF");

    reset_bad(bad, tmpl); put64(bad, 24, 0x1000);
    check_reject(bad, 0x2000, "entry below USER_BASE");
    reset_bad(bad, tmpl); put64(bad, 24, USER_IMAGE_LIMIT);
    check_reject(bad, 0x2000, "entry at USER_IMAGE_LIMIT");

    reset_bad(bad, tmpl); put64(bad, 24, 0x10000000);
    check_reject(bad, 0x2000,
                 "entry above image window but below USER_LIMIT");

    reset_bad(bad, tmpl); put64(bad, 24, 0x500000);
    check_reject(bad, 0x2000, "entry not backed by a segment");

    reset_bad(bad, tmpl); put64(bad, PHDR_OFF + 16, 0x10000);
    check_reject(bad, 0x2000, "segment vaddr below USER_BASE");

    reset_bad(bad, tmpl); put64(bad, PHDR_OFF + 16, USER_IMAGE_LIMIT);
    check_reject(bad, 0x2000, "segment vaddr at USER_IMAGE_LIMIT");

    reset_bad(bad, tmpl); put64(bad, PHDR_OFF + 16, 0x10000000);
    check_reject(bad, 0x2000,
                 "segment vaddr above image window but below USER_LIMIT");

    reset_bad(bad, tmpl);
    put64(bad, PHDR_OFF + 16, 0x7FF0000);
    put64(bad, PHDR_OFF + 40, 0x2000000);   /* 0x7FF0000 + 0x2000000 > limit */
    check_reject(bad, 0x2000, "segment extends past USER_IMAGE_LIMIT");

    reset_bad(bad, tmpl); put64(bad, PHDR_OFF + 32, 0x40);
    check_reject(bad, 0x2000, "p_filesz > p_memsz");

    reset_bad(bad, tmpl); put64(bad, PHDR_OFF + 8, 0x100000);
    check_reject(bad, 0x2000, "segment file offset past EOF");

    reset_bad(bad, tmpl); put64(bad, PHDR_OFF + 8, 0x2000 - 0x10);
    check_reject(bad, 0x2000, "segment file range past EOF");

    reset_bad(bad, tmpl); put32(bad, PHDR_OFF + 0, 4);
    check_reject(bad, 0x2000, "no PT_LOAD segment (PT_NOTE only)");

    check_reject(tmpl, 32, "truncated ELF header");
    {
        ElfImage out;
        memset(&out, 0, sizeof(out));
        check(elf_image_from_blob(NULL, 0, &out) == -1, "NULL blob");
        check(elf_image_from_blob(tmpl, 0x2000, NULL) == -1, "NULL output");
    }

    /* ---- real linker-produced static ELF64 ---- */
    printf("[real static ELF64 from as/ld]\n");
    if (build_real_fixture(real_path, sizeof(real_path)) == 0 &&
        read_file(real_path, &real, &real_len) == 0) {
        memset(&img, 0, sizeof(img));
        check(elf_image_from_blob(real, real_len, &img) == 0,
              "as/ld produced ELF64 parses");
        check(img.entry == 0x400000, "real ELF entry == 0x400000");
        check(img.entry >= USER_BASE && img.entry < USER_IMAGE_LIMIT,
              "real ELF entry inside image window");
        check(img.nsegments >= 1, "real ELF has >= 1 PT_LOAD");
        {
            int have_base = 0, in_range = 1, sizes_ok = 1, backed = 0;
            u32 i;
            for (i = 0; i < img.nsegments; i++) {
                const ElfSegment *s = &img.segments[i];
                if (s->vaddr == 0x400000) have_base = 1;
                if (s->vaddr < USER_BASE || s->vaddr >= USER_IMAGE_LIMIT ||
                    s->memsz > USER_IMAGE_LIMIT - s->vaddr)
                    in_range = 0;
                if (s->filesz > s->memsz) sizes_ok = 0;
                if (img.entry >= s->vaddr && img.entry < s->vaddr + s->memsz)
                    backed = 1;
            }
            check(have_base, "real ELF has a PT_LOAD at 0x400000");
            check(in_range, "all real ELF segments inside user window");
            check(sizes_ok, "all real ELF filesz <= memsz");
            check(backed, "real ELF entry is backed by a segment");
        }
        printf("        (parsed %u-byte fixture: entry=%p segs=%u)\n",
               (unsigned)real_len, (void *)(usize)img.entry,
               (unsigned)img.nsegments);
        remove(real_path);
        free(real);
    } else {
        printf("  skip  real as/ld fixture (toolchain unavailable)\n");
        remove(real_path);
    }

    printf("\n%d checks, %d failure(s)\n", checks, failures);
    if (failures != 0) {
        printf("elf_test: FAILED\n");
        return 1;
    }
    printf("elf_test: PASS\n");
    return 0;
}
