#include "rudy_gguf_tensor_inventory.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define RUDY_FSEEK64 _fseeki64
#define RUDY_FTELL64 _ftelli64
#else
#define RUDY_FSEEK64 fseeko
#define RUDY_FTELL64 ftello
#endif

#define RUDY_GGUF_MAGIC UINT32_C(0x46554747)

typedef struct RudyRawTensorEntry {
    RudyGgufTensorEntry info;
    uint64_t relative_offset;
} RudyRawTensorEntry;

static int read_u32(FILE *file, uint32_t *value) {
    return fread(value, sizeof(*value), 1, file) == 1;
}

static int read_u64(FILE *file, uint64_t *value) {
    return fread(value, sizeof(*value), 1, file) == 1;
}

static int skip_bytes(FILE *file, uint64_t bytes, int64_t end) {
    int64_t pos = RUDY_FTELL64(file);
    if (pos < 0 || pos > end || bytes > (uint64_t)(end - pos) ||
        bytes > (uint64_t)INT64_MAX) {
        return 0;
    }
    return RUDY_FSEEK64(file, (int64_t)bytes, SEEK_CUR) == 0;
}

static int read_text(FILE *file, char *out, size_t capacity, int64_t end) {
    uint64_t length = 0;
    if (!read_u64(file, &length) || !out || capacity == 0) return 0;

    int64_t pos = RUDY_FTELL64(file);
    if (pos < 0 || pos > end || length > (uint64_t)(end - pos)) return 0;

    size_t take = length < capacity - 1 ? (size_t)length : capacity - 1;
    if (take && fread(out, 1, take, file) != take) return 0;
    out[take] = '\0';
    return skip_bytes(file, length - take, end);
}

static unsigned scalar_size(uint32_t type) {
    switch (type) {
        case 0:
        case 1:
        case 7:
            return 1;
        case 2:
        case 3:
            return 2;
        case 4:
        case 5:
        case 6:
            return 4;
        case 10:
        case 11:
        case 12:
            return 8;
        default:
            return 0;
    }
}

static int skip_type(FILE *file, uint32_t type, int64_t end, int depth) {
    if (depth > 8) return 0;

    unsigned bytes = scalar_size(type);
    if (bytes) return skip_bytes(file, bytes, end);

    if (type == 8) {
        uint64_t length = 0;
        return read_u64(file, &length) && skip_bytes(file, length, end);
    }

    if (type == 9) {
        uint32_t element_type = 0;
        uint64_t count = 0;
        if (!read_u32(file, &element_type) || !read_u64(file, &count) ||
            count > UINT64_C(10000000)) {
            return 0;
        }

        unsigned each = scalar_size(element_type);
        if (each) {
            return count <= UINT64_MAX / each &&
                   skip_bytes(file, count * each, end);
        }

        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_type(file, element_type, end, depth + 1)) return 0;
        }
        return 1;
    }

    return 0;
}

static int parse_layer(const char *name) {
    if (!name) return -1;

    const char *cursor = name;
    const char *markers[] = {"blk.", "layers.", "layer."};
    for (size_t m = 0; m < sizeof(markers) / sizeof(markers[0]); ++m) {
        cursor = strstr(name, markers[m]);
        if (!cursor) continue;
        cursor += strlen(markers[m]);
        if (*cursor < '0' || *cursor > '9') continue;

        unsigned long layer = 0;
        while (*cursor >= '0' && *cursor <= '9') {
            unsigned digit = (unsigned)(*cursor - '0');
            if (layer > (unsigned long)(INT32_MAX - (int)digit) / 10ul) {
                return -1;
            }
            layer = layer * 10ul + digit;
            cursor++;
        }
        return (int32_t)layer;
    }
    return -1;
}

static int compare_offsets(const void *a, const void *b) {
    const RudyRawTensorEntry *left = (const RudyRawTensorEntry *)a;
    const RudyRawTensorEntry *right = (const RudyRawTensorEntry *)b;
    if (left->relative_offset < right->relative_offset) return -1;
    if (left->relative_offset > right->relative_offset) return 1;
    return strcmp(left->info.name, right->info.name);
}

void rudy_gguf_tensor_inventory_free(RudyGgufTensorInventory *inventory) {
    if (!inventory) return;
    free(inventory->entries);
    memset(inventory, 0, sizeof(*inventory));
}

int rudy_gguf_tensor_inventory_load(const char *path,
                                    RudyGgufTensorInventory *inventory) {
    if (!path || !inventory) return 0;
    memset(inventory, 0, sizeof(*inventory));

    FILE *file = fopen(path, "rb");
    if (!file) return 0;

    if (RUDY_FSEEK64(file, 0, SEEK_END) != 0) {
        fclose(file);
        return 0;
    }
    int64_t file_size = RUDY_FTELL64(file);
    if (file_size < 24 || RUDY_FSEEK64(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return 0;
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_count = 0;
    if (!read_u32(file, &magic) || magic != RUDY_GGUF_MAGIC ||
        !read_u32(file, &version) || version < 2 || version > 3 ||
        !read_u64(file, &tensor_count) ||
        !read_u64(file, &metadata_count) ||
        tensor_count == 0 || tensor_count > UINT64_C(1000000) ||
        metadata_count > UINT64_C(10000000) ||
        tensor_count > SIZE_MAX / sizeof(RudyRawTensorEntry)) {
        fclose(file);
        return 0;
    }

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < metadata_count; ++i) {
        char key[256] = {0};
        uint32_t type = 0;
        if (!read_text(file, key, sizeof(key), file_size) ||
            !read_u32(file, &type)) {
            fclose(file);
            return 0;
        }

        if (strcmp(key, "general.alignment") == 0 && type == 4) {
            uint32_t value = 0;
            if (!read_u32(file, &value) || value == 0 ||
                (value & (value - 1)) != 0 || value > (1u << 20)) {
                fclose(file);
                return 0;
            }
            alignment = value;
        } else if (!skip_type(file, type, file_size, 0)) {
            fclose(file);
            return 0;
        }
    }

    RudyRawTensorEntry *raw =
        (RudyRawTensorEntry *)calloc((size_t)tensor_count, sizeof(*raw));
    if (!raw) {
        fclose(file);
        return 0;
    }

    int valid = 1;
    for (uint64_t i = 0; i < tensor_count && valid; ++i) {
        uint32_t ndim = 0;
        uint32_t quant = 0;
        uint64_t elements = 1;
        uint64_t relative_offset = 0;

        if (!read_text(file, raw[i].info.name,
                       sizeof(raw[i].info.name), file_size) ||
            raw[i].info.name[0] == '\0' ||
            !read_u32(file, &ndim) || ndim == 0 || ndim > 8) {
            valid = 0;
            break;
        }

        for (uint32_t d = 0; d < ndim; ++d) {
            uint64_t dim = 0;
            if (!read_u64(file, &dim) || dim == 0 ||
                elements > UINT64_MAX / dim) {
                valid = 0;
                break;
            }
            elements *= dim;
        }

        if (!valid || !read_u32(file, &quant) ||
            !read_u64(file, &relative_offset)) {
            valid = 0;
            break;
        }

        raw[i].relative_offset = relative_offset;
        raw[i].info.elements = elements;
        raw[i].info.quant_type = quant;
        raw[i].info.layer = parse_layer(raw[i].info.name);
    }

    int64_t table_end = RUDY_FTELL64(file);
    if (!valid || table_end < 0) {
        free(raw);
        fclose(file);
        return 0;
    }

    uint64_t table_end_u = (uint64_t)table_end;
    uint64_t data_offset =
        (table_end_u + (uint64_t)alignment - 1) &
        ~((uint64_t)alignment - 1);
    if (data_offset > (uint64_t)file_size) {
        free(raw);
        fclose(file);
        return 0;
    }

    qsort(raw, (size_t)tensor_count, sizeof(*raw), compare_offsets);

    for (uint64_t i = 0; i < tensor_count; ++i) {
        uint64_t rel = raw[i].relative_offset;
        if (rel > (uint64_t)file_size - data_offset) {
            valid = 0;
            break;
        }

        uint64_t next_rel =
            i + 1 < tensor_count ? raw[i + 1].relative_offset :
            (uint64_t)file_size - data_offset;
        if (next_rel <= rel ||
            next_rel > (uint64_t)file_size - data_offset) {
            valid = 0;
            break;
        }

        raw[i].info.file_offset = data_offset + rel;
        raw[i].info.storage_span = next_rel - rel;
    }

    if (!valid) {
        free(raw);
        fclose(file);
        return 0;
    }

    inventory->entries = (RudyGgufTensorEntry *)calloc(
        (size_t)tensor_count, sizeof(*inventory->entries));
    if (!inventory->entries) {
        free(raw);
        fclose(file);
        return 0;
    }

    for (uint64_t i = 0; i < tensor_count; ++i) {
        inventory->entries[i] = raw[i].info;
    }
    inventory->count = (size_t)tensor_count;
    inventory->data_offset = data_offset;
    inventory->file_size = (uint64_t)file_size;
    inventory->alignment = alignment;

    free(raw);
    fclose(file);
    return 1;
}
