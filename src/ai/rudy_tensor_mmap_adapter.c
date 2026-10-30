#include "rudy_tensor_mmap_adapter.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

int rudy_mapped_file_open(RudyMappedFile *mapping, const char *path) {
    if (!mapping || !path || !path[0]) return 0;
    memset(mapping, 0, sizeof(*mapping));
    mapping->os_fd = -1;

#ifdef _WIN32
    HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return 0;

    LARGE_INTEGER size;
    if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0) {
        CloseHandle(file);
        return 0;
    }

    HANDLE file_mapping = CreateFileMappingA(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!file_mapping) {
        CloseHandle(file);
        return 0;
    }

    void *address = MapViewOfFile(file_mapping, FILE_MAP_READ, 0, 0, 0);
    if (!address) {
        CloseHandle(file_mapping);
        CloseHandle(file);
        return 0;
    }

    mapping->address = address;
    mapping->size = (uint64_t)size.QuadPart;
    mapping->os_file = (void *)file;
    mapping->os_mapping = (void *)file_mapping;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return 0;
    }

    void *address = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (address == MAP_FAILED) {
        close(fd);
        return 0;
    }

    mapping->address = address;
    mapping->size = (uint64_t)st.st_size;
    mapping->os_fd = fd;
#endif

    mapping->open = 1;
    return 1;
}

void rudy_mapped_file_close(RudyMappedFile *mapping) {
    if (!mapping || !mapping->open) return;

#ifdef _WIN32
    if (mapping->address) UnmapViewOfFile(mapping->address);
    if (mapping->os_mapping) CloseHandle((HANDLE)mapping->os_mapping);
    if (mapping->os_file) CloseHandle((HANDLE)mapping->os_file);
#else
    if (mapping->address && mapping->size <= (uint64_t)SIZE_MAX) {
        munmap(mapping->address, (size_t)mapping->size);
    }
    if (mapping->os_fd >= 0) close(mapping->os_fd);
#endif

    memset(mapping, 0, sizeof(*mapping));
    mapping->os_fd = -1;
}

int rudy_mapped_file_prefetch(RudyMappedFile *mapping,
                              uint64_t offset,
                              uint64_t bytes) {
    if (!mapping || !mapping->open || !mapping->address || bytes == 0 ||
        offset >= mapping->size || bytes > mapping->size - offset ||
        offset > (uint64_t)SIZE_MAX || bytes > (uint64_t)SIZE_MAX) {
        return 0;
    }

#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY entry;
    entry.VirtualAddress = (unsigned char *)mapping->address + (size_t)offset;
    entry.NumberOfBytes = (SIZE_T)bytes;
    return PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) != 0;
#else
#ifdef MADV_WILLNEED
    (void)madvise((unsigned char *)mapping->address + (size_t)offset,
                  (size_t)bytes,
                  MADV_WILLNEED);
#endif
    return 1;
#endif
}

int rudy_transfer_copy_mmap_to_memory(void *ctx,
                                      uint64_t tensor_id,
                                      const void *source_handle,
                                      void *destination_handle,
                                      uint64_t bytes,
                                      RudyTransferCancelFn should_cancel,
                                      void *cancel_ctx) {
    (void)ctx;
    (void)tensor_id;

    const RudyMmapReadHandle *source = (const RudyMmapReadHandle *)source_handle;
    RudyMemoryWriteHandle *destination = (RudyMemoryWriteHandle *)destination_handle;

    if (!source || !source->mapping || !source->mapping->open ||
        !source->mapping->address || !destination || !destination->data ||
        bytes == 0 || destination->capacity < bytes ||
        source->offset >= source->mapping->size ||
        bytes > source->mapping->size - source->offset ||
        source->offset > (uint64_t)SIZE_MAX || bytes > (uint64_t)SIZE_MAX) {
        return 0;
    }

    (void)rudy_mapped_file_prefetch(source->mapping, source->offset, bytes);

    size_t chunk = source->chunk_bytes ? source->chunk_bytes : (size_t)(1024 * 1024);
    if ((uint64_t)chunk > bytes) chunk = (size_t)bytes;
    if (chunk == 0) return 0;

    const unsigned char *base =
        (const unsigned char *)source->mapping->address + (size_t)source->offset;

    uint64_t copied = 0;
    while (copied < bytes) {
        if (should_cancel && should_cancel(cancel_ctx)) {
            memset(destination->data, 0, (size_t)bytes);
            return 0;
        }

        uint64_t remaining = bytes - copied;
        size_t current = remaining < (uint64_t)chunk ? (size_t)remaining : chunk;
        memcpy(destination->data + (size_t)copied,
               base + (size_t)copied,
               current);
        copied += (uint64_t)current;
    }

    return 1;
}
