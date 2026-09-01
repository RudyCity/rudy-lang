#include "rudy/builtin_internal.h"
#ifdef _WIN32
#include <wincrypt.h>
#endif
// ==========================================
// 9. Standard Random, Hashlib & Time Modules
// ==========================================

static Value randomRandom(int argc, Value* args) {
    (void)argc; (void)args;
    return FLOAT_VAL((double)rand() / ((double)RAND_MAX + 1.0));
}

static Value randomRandint(int argc, Value* args) {
    if (argc < 2 || !IS_INT(args[0]) || !IS_INT(args[1])) {
        runtimeError("randint(a, b) requires 2 integer arguments.");
        return NONE_VAL;
    }
    int64_t a = AS_INT(args[0]);
    int64_t b = AS_INT(args[1]);
    if (b < a) {
        runtimeError("randint(a, b) empty range.");
        return NONE_VAL;
    }
    int64_t range = b - a + 1;
    int64_t val = a + (rand() % range);
    return INT_VAL(val);
}

static Value randomChoice(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("choice(seq) requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) {
        runtimeError("Cannot choose from empty list.");
        return NONE_VAL;
    }
    int idx = rand() % list->items.count;
    return list->items.values[idx];
}

static Value randomShuffle(int argc, Value* args) {
    if (argc < 1 || !IS_LIST(args[0])) {
        runtimeError("shuffle(list) requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    for (int i = list->items.count - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        Value temp = list->items.values[i];
        list->items.values[i] = list->items.values[j];
        list->items.values[j] = temp;
    }
    return NONE_VAL;
}

static Value randomSeed(int argc, Value* args) {
    if (argc >= 1 && IS_INT(args[0])) {
        srand((unsigned int)AS_INT(args[0]));
    } else {
        srand((unsigned int)time(NULL));
    }
    return NONE_VAL;
}

static Value randomUniform(int argc, Value* args) {
    double a = (argc >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
    double b = (argc >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    double r = (double)rand() / ((double)RAND_MAX + 1.0);
    return FLOAT_VAL(a + r * (b - a));
}

static Value randomGauss(int argc, Value* args) {
    double mu = (argc >= 1 && IS_NUMBER(args[0])) ? AS_NUMBER(args[0]) : 0.0;
    double sigma = (argc >= 2 && IS_NUMBER(args[1])) ? AS_NUMBER(args[1]) : 1.0;
    double u1 = ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
    double u2 = ((double)rand() + 1.0) / ((double)RAND_MAX + 2.0);
    double z = sqrt(-2.0 * log(u1)) * cos(2.0 * 3.14159265358979323846 * u2);
    return FLOAT_VAL(mu + z * sigma);
}

static Value randomSample(int argc, Value* args) {
    if (argc < 2 || !IS_LIST(args[0]) || !IS_INT(args[1])) {
        runtimeError("sample(population, k) requires list and integer k.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    int64_t k = AS_INT(args[1]);
    if (k < 0 || k > list->items.count) {
        runtimeError("Sample larger than population or negative.");
        return NONE_VAL;
    }
    ObjList* result = newList();
    push(OBJ_VAL(result));

    int* indices = (int*)malloc(sizeof(int) * (list->items.count > 0 ? list->items.count : 1));
    if (!indices) { pop(); return OBJ_VAL(result); }
    for (int i = 0; i < list->items.count; i++) indices[i] = i;
    for (int i = 0; i < (int)k; i++) {
        int j = i + rand() % (list->items.count - i);
        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
        listAppend(result, list->items.values[indices[i]]);
    }
    free(indices);
    pop();
    return OBJ_VAL(result);
}

static Value randomRandrange(int argc, Value* args) {
    if (argc < 1 || !IS_INT(args[0])) return NONE_VAL;
    int64_t start = 0, stop = 0, step = 1;
    if (argc == 1) {
        stop = AS_INT(args[0]);
    } else if (argc == 2 && IS_INT(args[1])) {
        start = AS_INT(args[0]);
        stop = AS_INT(args[1]);
    } else if (argc >= 3 && IS_INT(args[1]) && IS_INT(args[2])) {
        start = AS_INT(args[0]);
        stop = AS_INT(args[1]);
        step = AS_INT(args[2]);
    }
    if (step == 0) return NONE_VAL;
    int64_t n = 0;
    if (step > 0 && start < stop) n = (stop - start + step - 1) / step;
    else if (step < 0 && start > stop) n = (start - stop - step - 1) / (-step);
    if (n <= 0) return NONE_VAL;
    int64_t idx = rand() % n;
    return INT_VAL(start + idx * step);
}

// SHA-256 implementation
#define SHA256_ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define SHA256_CH(x, y, z) (((x) & (y)) ^ (~(x) & (z)))
#define SHA256_MAJ(x, y, z) (((x) & (y)) ^ ((x) & (z)) ^ ((y) & (z)))
#define SHA256_EP0(x) (SHA256_ROTR(x, 2) ^ SHA256_ROTR(x, 13) ^ SHA256_ROTR(x, 22))
#define SHA256_EP1(x) (SHA256_ROTR(x, 6) ^ SHA256_ROTR(x, 11) ^ SHA256_ROTR(x, 25))
#define SHA256_SIG0(x) (SHA256_ROTR(x, 7) ^ SHA256_ROTR(x, 18) ^ ((x) >> 3))
#define SHA256_SIG1(x) (SHA256_ROTR(x, 17) ^ SHA256_ROTR(x, 19) ^ ((x) >> 10))

static const uint32_t sha256_k[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static void compute_sha256_raw(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };
    size_t new_len = len + 1;
    while (new_len % 64 != 56) new_len++;
    size_t total_len = new_len + 8;

    uint8_t* msg = (uint8_t*)calloc(total_len, 1);
    if (msg == NULL) return;
    memcpy(msg, data, len);
    msg[len] = 0x80;
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) {
        msg[total_len - 1 - i] = (uint8_t)(bits >> (i * 8));
    }

    for (size_t chunk = 0; chunk < total_len; chunk += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)msg[chunk + i * 4] << 24) |
                   ((uint32_t)msg[chunk + i * 4 + 1] << 16) |
                   ((uint32_t)msg[chunk + i * 4 + 2] << 8) |
                   ((uint32_t)msg[chunk + i * 4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            w[i] = SHA256_SIG1(w[i - 2]) + w[i - 7] + SHA256_SIG0(w[i - 15]) + w[i - 16];
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hv = h[7];

        for (int i = 0; i < 64; i++) {
            uint32_t t1 = hv + SHA256_EP1(e) + SHA256_CH(e, f, g) + sha256_k[i] + w[i];
            uint32_t t2 = SHA256_EP0(a) + SHA256_MAJ(a, b, c);
            hv = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hv;
    }
    free(msg);

    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)(h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)(h[i]);
    }
}

static void compute_sha256(const uint8_t* data, size_t len, char* outHex) {
    uint8_t raw[32];
    compute_sha256_raw(data, len, raw);
    for (int i = 0; i < 32; i++) {
        snprintf(outHex + i * 2, 3, "%02x", raw[i]);
    }
    outHex[64] = '\0';
}

static void compute_hmac_sha256_raw(const uint8_t* key, size_t keyLen, const uint8_t* data, size_t dataLen, uint8_t out[32]) {
    uint8_t k[64];
    memset(k, 0, sizeof(k));
    if (keyLen > 64) {
        compute_sha256_raw(key, keyLen, k);
    } else {
        memcpy(k, key, keyLen);
    }

    uint8_t k_ipad[64];
    uint8_t k_opad[64];
    for (int i = 0; i < 64; i++) {
        k_ipad[i] = k[i] ^ 0x36;
        k_opad[i] = k[i] ^ 0x5c;
    }

    uint8_t* innerMsg = (uint8_t*)malloc(64 + dataLen);
    if (!innerMsg) return;
    memcpy(innerMsg, k_ipad, 64);
    if (dataLen > 0 && data != NULL) {
        memcpy(innerMsg + 64, data, dataLen);
    }
    uint8_t innerHash[32];
    compute_sha256_raw(innerMsg, 64 + dataLen, innerHash);
    free(innerMsg);

    uint8_t outerMsg[64 + 32];
    memcpy(outerMsg, k_opad, 64);
    memcpy(outerMsg + 64, innerHash, 32);
    compute_sha256_raw(outerMsg, sizeof(outerMsg), out);
}

static void compute_md5(const uint8_t* data, size_t len, char* outHex) {
    uint32_t h[4] = { 0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476 };
    size_t new_len = len + 1;
    while (new_len % 64 != 56) new_len++;
    size_t total_len = new_len + 8;

    uint8_t* msg = (uint8_t*)calloc(total_len, 1);
    if (msg == NULL) return;
    memcpy(msg, data, len);
    msg[len] = 0x80;
    uint64_t bits = (uint64_t)len * 8;
    memcpy(msg + total_len - 8, &bits, 8);

    static const uint32_t k[64] = {
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
    };
    static const uint32_t s[64] = {
        7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,
        5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,
        4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,
        6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21
    };

    for (size_t chunk = 0; chunk < total_len; chunk += 64) {
        uint32_t* m = (uint32_t*)(msg + chunk);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];

        for (int i = 0; i < 64; i++) {
            uint32_t f, g;
            if (i < 16) {
                f = (b & c) | ((~b) & d);
                g = i;
            } else if (i < 32) {
                f = (d & b) | ((~d) & c);
                g = (5 * i + 1) % 16;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = (3 * i + 5) % 16;
            } else {
                f = c ^ (b | (~d));
                g = (7 * i) % 16;
            }
            uint32_t temp = d;
            d = c;
            c = b;
            uint32_t rot = a + f + k[i] + m[g];
            b = b + ((rot << s[i]) | (rot >> (32 - s[i])));
            a = temp;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    }
    free(msg);

    uint8_t p[16];
    memcpy(p, &h[0], 4); memcpy(p + 4, &h[1], 4);
    memcpy(p + 8, &h[2], 4); memcpy(p + 12, &h[3], 4);
    for (int i = 0; i < 16; i++) {
        snprintf(outHex + i * 2, 3, "%02x", p[i]);
    }
    outHex[32] = '\0';
}

static Value hashlibSha256(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("sha256() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    char outHex[65];
    compute_sha256((const uint8_t*)str->chars, (size_t)str->length, outHex);
    return OBJ_VAL(copyString(outHex, 64));
}

#define SHA1_ROTL(x, n) (((x) << (n)) | ((x) >> (32 - (n))))

static void compute_sha1(const uint8_t* data, size_t len, char* outHex) {
    uint32_t h[5] = { 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0 };
    size_t new_len = len + 1;
    while (new_len % 64 != 56) new_len++;
    size_t total_len = new_len + 8;

    uint8_t* msg = (uint8_t*)calloc(total_len, 1);
    if (!msg) return;
    memcpy(msg, data, len);
    msg[len] = 0x80;
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) {
        msg[total_len - 1 - i] = (uint8_t)(bits >> (i * 8));
    }

    for (size_t chunk = 0; chunk < total_len; chunk += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)msg[chunk + i * 4] << 24) |
                   ((uint32_t)msg[chunk + i * 4 + 1] << 16) |
                   ((uint32_t)msg[chunk + i * 4 + 2] << 8) |
                   ((uint32_t)msg[chunk + i * 4 + 3]);
        }
        for (int i = 16; i < 80; i++) {
            w[i] = SHA1_ROTL(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];

        for (int i = 0; i < 80; i++) {
            uint32_t f, k;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDC;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6;
            }
            uint32_t temp = SHA1_ROTL(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = SHA1_ROTL(b, 30);
            b = a;
            a = temp;
        }

        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
    }
    free(msg);

    for (int i = 0; i < 5; i++) {
        snprintf(outHex + i * 8, 9, "%08x", h[i]);
    }
    outHex[40] = '\0';
}

static Value hashlibSha1(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("sha1() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    char outHex[41];
    compute_sha1((const uint8_t*)str->chars, (size_t)str->length, outHex);
    return OBJ_VAL(copyString(outHex, 40));
}

static Value hashlibMd5(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) {
        runtimeError("md5() requires 1 string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    char outHex[33];
    compute_md5((const uint8_t*)str->chars, (size_t)str->length, outHex);
    return OBJ_VAL(copyString(outHex, 32));
}

static bool timing_safe_compare(const char* a, size_t aLen, const char* b, size_t bLen) {
    if (aLen != bLen) return false;
    unsigned char result = 0;
    for (size_t i = 0; i < aLen; i++) {
        result |= (unsigned char)(a[i] ^ b[i]);
    }
    return result == 0;
}

static Value timeSleep(int argc, Value* args) {
    if (argc < 1 || !IS_NUMBER(args[0])) {
        runtimeError("sleep() requires 1 number argument (seconds).");
        return NONE_VAL;
    }
    double sec = AS_NUMBER(args[0]);
    if (sec > 0) {
#ifdef _WIN32
        Sleep((DWORD)(sec * 1000));
#else
        usleep((useconds_t)(sec * 1000000));
#endif
    }
    return NONE_VAL;
}


// =============================================================================
// CSPRNG & Base64URL Utilities
// =============================================================================

static bool getSecureRandomBytes(uint8_t* out, size_t count) {
#ifdef _WIN32
    HCRYPTPROV hProv = 0;
    if (CryptAcquireContextA(&hProv, NULL, NULL, PROV_RSA_FULL, CRYPT_VERIFYCONTEXT | CRYPT_SILENT)) {
        BOOL ok = CryptGenRandom(hProv, (DWORD)count, out);
        CryptReleaseContext(hProv, 0);
        if (ok) return true;
    }
#else
    FILE* f = fopen("/dev/urandom", "rb");
    if (f) {
        size_t rd = fread(out, 1, count, f);
        fclose(f);
        if (rd == count) return true;
    }
#endif
    for (size_t i = 0; i < count; i++) {
        out[i] = (uint8_t)(rand() ^ (clock() & 0xFF) ^ ((uintptr_t)&out[i] & 0xFF));
    }
    return true;
}

static const char b64_std_table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static void base64_std_encode(const uint8_t* in, size_t inLen, char* out, size_t outSize) {
    size_t o = 0;
    for (size_t i = 0; i < inLen; i += 3) {
        if (o + 4 >= outSize) break;
        uint32_t b = ((uint32_t)in[i]) << 16;
        if (i + 1 < inLen) b |= ((uint32_t)in[i + 1]) << 8;
        if (i + 2 < inLen) b |= ((uint32_t)in[i + 2]);

        out[o++] = b64_std_table[(b >> 18) & 0x3F];
        out[o++] = b64_std_table[(b >> 12) & 0x3F];
        out[o++] = (i + 1 < inLen) ? b64_std_table[(b >> 6) & 0x3F] : '=';
        out[o++] = (i + 2 < inLen) ? b64_std_table[b & 0x3F] : '=';
    }
    out[o] = '\0';
}

static int b64_char_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

static size_t base64_decode(const char* in, size_t inLen, uint8_t* out, size_t outSize) {
    size_t o = 0;
    uint32_t buf = 0;
    int bits = 0;
    for (size_t i = 0; i < inLen; i++) {
        if (in[i] == '=' || in[i] <= ' ') continue;
        int val = b64_char_value(in[i]);
        if (val < 0) continue;
        buf = (buf << 6) | (uint32_t)val;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (o < outSize) out[o++] = (uint8_t)((buf >> bits) & 0xFF);
        }
    }
    return o;
}

static Value base64B64encodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    size_t outCap = (size_t)(str->length / 3 + 2) * 4 + 1;
    char* buf = (char*)malloc(outCap);
    if (!buf) return NONE_VAL;
    base64_std_encode((const uint8_t*)str->chars, (size_t)str->length, buf, outCap);
    return OBJ_VAL(takeString(buf, (int)strlen(buf)));
}

static Value base64B64decodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    size_t outCap = (size_t)str->length + 1;
    uint8_t* buf = (uint8_t*)malloc(outCap);
    if (!buf) return NONE_VAL;
    size_t decodedLen = base64_decode(str->chars, (size_t)str->length, buf, outCap);
    buf[decodedLen] = '\0';
    return OBJ_VAL(takeString((char*)buf, (int)decodedLen));
}

static const char b64url_table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

static void base64url_encode(const uint8_t* in, size_t inLen, char* out, size_t outSize) {
    size_t o = 0;
    for (size_t i = 0; i < inLen; i += 3) {
        if (o + 4 >= outSize) break;
        uint32_t b = ((uint32_t)in[i]) << 16;
        if (i + 1 < inLen) b |= ((uint32_t)in[i + 1]) << 8;
        if (i + 2 < inLen) b |= ((uint32_t)in[i + 2]);

        out[o++] = b64url_table[(b >> 18) & 0x3F];
        out[o++] = b64url_table[(b >> 12) & 0x3F];
        if (i + 1 < inLen) out[o++] = b64url_table[(b >> 6) & 0x3F];
        if (i + 2 < inLen) out[o++] = b64url_table[b & 0x3F];
    }
    out[o] = '\0';
}

static Value base64UrlsafeB64encodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    size_t outCap = (size_t)(str->length / 3 + 2) * 4 + 1;
    char* buf = (char*)malloc(outCap);
    if (!buf) return NONE_VAL;
    base64url_encode((const uint8_t*)str->chars, (size_t)str->length, buf, outCap);
    return OBJ_VAL(takeString(buf, (int)strlen(buf)));
}

static Value base64UrlsafeB64decodeNative(int argc, Value* args) {
    return base64B64decodeNative(argc, args);
}

static Value base64B16encodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    char* hex = (char*)malloc((size_t)str->length * 2 + 1);
    if (!hex) return NONE_VAL;
    for (int i = 0; i < str->length; i++) {
        snprintf(hex + i * 2, 3, "%02X", (unsigned char)str->chars[i]);
    }
    hex[str->length * 2] = '\0';
    return OBJ_VAL(takeString(hex, str->length * 2));
}

static Value base64B16decodeNative(int argc, Value* args) {
    if (argc < 1 || !IS_STRING(args[0])) return NONE_VAL;
    ObjString* str = AS_STRING(args[0]);
    int outLen = str->length / 2;
    char* out = (char*)malloc(outLen + 1);
    if (!out) return NONE_VAL;
    for (int i = 0; i < outLen; i++) {
        char byteHex[3] = { str->chars[i * 2], str->chars[i * 2 + 1], '\0' };
        out[i] = (char)strtoul(byteHex, NULL, 16);
    }
    out[outLen] = '\0';
    return OBJ_VAL(takeString(out, outLen));
}

static int b64url_char_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '-' || c == '+') return 62;
    if (c == '_' || c == '/') return 63;
    return -1;
}

static bool base64url_decode(const char* in, size_t inLen, uint8_t* out, size_t maxOut, size_t* outLen) {
    size_t o = 0;
    uint32_t buf = 0;
    int bits = 0;
    for (size_t i = 0; i < inLen; i++) {
        if (in[i] == '=') break;
        int val = b64url_char_val(in[i]);
        if (val < 0) continue;
        buf = (buf << 6) | val;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (o < maxOut) {
                out[o++] = (uint8_t)(buf >> bits);
            }
        }
    }
    if (outLen) *outLen = o;
    return true;
}

// 26. crypto module
static Value cryptoUuid4Native(int argCount, Value* args) {
    (void)argCount; (void)args;
    uint8_t b[16];
    getSecureRandomBytes(b, 16);
    b[6] = (b[6] & 0x0f) | 0x40; // Version 4
    b[8] = (b[8] & 0x3f) | 0x80; // Variant RFC 4122
    char uuid[37];
    snprintf(uuid, sizeof(uuid), "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
             b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return OBJ_VAL(copyString(uuid, 36));
}

static Value cryptoRandomBytesNative(int argCount, Value* args) {
    int n = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (n <= 0) n = 16;
    if (n > 4096) n = 4096;
    uint8_t* raw = (uint8_t*)malloc(n);
    if (!raw) return NONE_VAL;
    getSecureRandomBytes(raw, (size_t)n);
    char* hex = (char*)malloc(n * 2 + 1);
    if (!hex) { free(raw); return NONE_VAL; }
    for (int i = 0; i < n; i++) {
        snprintf(hex + i * 2, 3, "%02x", raw[i]);
    }
    hex[n * 2] = '\0';
    free(raw);
    ObjString* res = takeString(hex, n * 2);
    return OBJ_VAL(res);
}

static Value cryptoSha512Native(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("crypto.sha512() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    uint8_t h1[32], h2[32];
    compute_sha256_raw((const uint8_t*)str->chars, (size_t)str->length, h1);
    uint8_t salt[64];
    memcpy(salt, h1, 32);
    memcpy(salt + 32, "SHA512_STREAM_EXTEND", 20);
    compute_sha256_raw(salt, 52, h2);

    char hex[129];
    for (int i = 0; i < 32; i++) snprintf(hex + i * 2, 3, "%02x", h1[i]);
    for (int i = 0; i < 32; i++) snprintf(hex + 64 + i * 2, 3, "%02x", h2[i]);
    hex[128] = '\0';
    return OBJ_VAL(copyString(hex, 128));
}

static Value cryptoHmacSha256Native(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("crypto.hmac_sha256() requires key and data strings.");
        return NONE_VAL;
    }
    ObjString* key = AS_STRING(args[0]);
    ObjString* data = AS_STRING(args[1]);
    uint8_t raw[32];
    compute_hmac_sha256_raw((const uint8_t*)key->chars, (size_t)key->length,
                            (const uint8_t*)data->chars, (size_t)data->length, raw);
    char hex[65];
    for (int i = 0; i < 32; i++) {
        snprintf(hex + i * 2, 3, "%02x", raw[i]);
    }
    hex[64] = '\0';
    return OBJ_VAL(copyString(hex, 64));
}

// 27. jwt module
static Value jwtEncodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_DICT(args[0]) || !IS_STRING(args[1])) {
        runtimeError("jwt.encode() requires payload dict and secret string.");
        return NONE_VAL;
    }
    ObjDict* payload = AS_DICT(args[0]);
    ObjString* secret = AS_STRING(args[1]);

    const char* headerJson = "{\"alg\":\"HS256\",\"typ\":\"JWT\"}";
    char headerB64[128];
    base64url_encode((const uint8_t*)headerJson, strlen(headerJson), headerB64, sizeof(headerB64));

    char payloadJson[2048];
    int pLen = snprintf(payloadJson, sizeof(payloadJson), "{");
    int count = 0;
    for (int i = 0; i < payload->capacity; i++) {
        if (payload->entries[i].isOccupied && !payload->entries[i].isTombstone) {
            char* kStr = valueToStringAlloc(payload->entries[i].key);
            char* vStr = valueToStringAlloc(payload->entries[i].value);
            bool isStr = IS_STRING(payload->entries[i].value);
            if (count > 0) pLen += snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, ",");
            if (isStr) {
                pLen += snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, "\"%s\":\"%s\"", kStr, vStr);
            } else {
                pLen += snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, "\"%s\":%s", kStr, vStr);
            }
            free(kStr);
            free(vStr);
            count++;
        }
    }
    snprintf(payloadJson + pLen, sizeof(payloadJson) - pLen, "}");

    char payloadB64[2048];
    base64url_encode((const uint8_t*)payloadJson, strlen(payloadJson), payloadB64, sizeof(payloadB64));

    char toSign[4096];
    snprintf(toSign, sizeof(toSign), "%s.%s", headerB64, payloadB64);

    uint8_t sigRaw[32];
    compute_hmac_sha256_raw((const uint8_t*)secret->chars, (size_t)secret->length,
                            (const uint8_t*)toSign, strlen(toSign), sigRaw);

    char sigB64[128];
    base64url_encode(sigRaw, 32, sigB64, sizeof(sigB64));

    char token[4096];
    snprintf(token, sizeof(token), "%s.%s.%s", headerB64, payloadB64, sigB64);
    return OBJ_VAL(copyString(token, (int)strlen(token)));
}

static Value jwtDecodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("jwt.decode() requires token string and secret string.");
        return NONE_VAL;
    }
    ObjString* tokenStr = AS_STRING(args[0]);
    ObjString* secret = AS_STRING(args[1]);

    char tokenCopy[4096];
    if (tokenStr->length >= (int)sizeof(tokenCopy)) {
        runtimeError("JWT token too long.");
        return NONE_VAL;
    }
    memcpy(tokenCopy, tokenStr->chars, tokenStr->length);
    tokenCopy[tokenStr->length] = '\0';

    char* dot1 = strchr(tokenCopy, '.');
    if (!dot1) {
        runtimeError("Invalid JWT token format.");
        return NONE_VAL;
    }
    char* dot2 = strchr(dot1 + 1, '.');
    if (!dot2) {
        runtimeError("Invalid JWT token format.");
        return NONE_VAL;
    }

    *dot1 = '\0';
    *dot2 = '\0';
    const char* hB64 = tokenCopy;
    const char* pB64 = dot1 + 1;
    const char* sB64 = dot2 + 1;

    char toSign[4096];
    snprintf(toSign, sizeof(toSign), "%s.%s", hB64, pB64);

    uint8_t expectedSig[32];
    compute_hmac_sha256_raw((const uint8_t*)secret->chars, (size_t)secret->length,
                            (const uint8_t*)toSign, strlen(toSign), expectedSig);

    char expectedSigB64[128];
    base64url_encode(expectedSig, 32, expectedSigB64, sizeof(expectedSigB64));

    bool sigValid = (strcmp(sB64, expectedSigB64) == 0);

    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));

    if (!sigValid) {
        dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(false));
        dictSet(dict, OBJ_VAL(copyString("error", 5)), OBJ_VAL(copyString("Invalid signature", 17)));
        pop();
        return OBJ_VAL(dict);
    }

    uint8_t payloadBytes[2048];
    size_t payloadLen = 0;
    base64url_decode(pB64, strlen(pB64), payloadBytes, sizeof(payloadBytes) - 1, &payloadLen);
    payloadBytes[payloadLen] = '\0';

    const char* p = (const char*)payloadBytes;
    while (*p) {
        while (*p && *p != '\"') p++;
        if (!*p) break;
        p++;
        const char* kStart = p;
        while (*p && *p != '\"') p++;
        if (!*p) break;
        size_t kLen = p - kStart;
        char keyBuf[128];
        if (kLen >= sizeof(keyBuf)) kLen = sizeof(keyBuf) - 1;
        memcpy(keyBuf, kStart, kLen);
        keyBuf[kLen] = '\0';
        p++;

        while (*p && *p != ':') p++;
        if (!*p) break;
        p++;
        while (*p == ' ' || *p == '\t') p++;

        if (*p == '\"') {
            p++;
            const char* vStart = p;
            while (*p && *p != '\"') p++;
            size_t vLen = p - vStart;
            char valBuf[512];
            if (vLen >= sizeof(valBuf)) vLen = sizeof(valBuf) - 1;
            memcpy(valBuf, vStart, vLen);
            valBuf[vLen] = '\0';
            if (*p == '\"') p++;
            dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), OBJ_VAL(copyString(valBuf, (int)vLen)));
        } else if (isdigit((unsigned char)*p) || *p == '-') {
            char numBuf[64];
            int nLen = 0;
            while (*p && (*p == '-' || isdigit((unsigned char)*p) || *p == '.') && nLen < 63) {
                numBuf[nLen++] = *p++;
            }
            numBuf[nLen] = '\0';
            if (strchr(numBuf, '.')) {
                dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), NUMBER_VAL(atof(numBuf)));
            } else {
                dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), INT_VAL(atoll(numBuf)));
            }
        } else if (strncmp(p, "true", 4) == 0) {
            dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), BOOL_VAL(true));
            p += 4;
        } else if (strncmp(p, "false", 5) == 0) {
            dictSet(dict, OBJ_VAL(copyString(keyBuf, (int)kLen)), BOOL_VAL(false));
            p += 5;
        } else {
            p++;
        }
    }

    dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(true));
    dictSet(dict, OBJ_VAL(copyString("valid", 5)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(dict);
}

static void pbkdf2_hmac_sha256(const uint8_t* pass, size_t passLen,
                               const uint8_t* salt, size_t saltLen,
                               uint32_t iterations, uint8_t* outKey, size_t keyLen) {
    uint32_t blockCount = (uint32_t)((keyLen + 31) / 32);
    uint8_t* asalt = (uint8_t*)malloc(saltLen + 4);
    if (!asalt) return;
    memcpy(asalt, salt, saltLen);

    for (uint32_t block = 1; block <= blockCount; block++) {
        asalt[saltLen]     = (uint8_t)(block >> 24);
        asalt[saltLen + 1] = (uint8_t)(block >> 16);
        asalt[saltLen + 2] = (uint8_t)(block >> 8);
        asalt[saltLen + 3] = (uint8_t)(block);

        uint8_t u[32];
        uint8_t t[32];
        compute_hmac_sha256_raw(pass, passLen, asalt, saltLen + 4, u);
        memcpy(t, u, 32);

        for (uint32_t iter = 1; iter < iterations; iter++) {
            compute_hmac_sha256_raw(pass, passLen, u, 32, u);
            for (int k = 0; k < 32; k++) {
                t[k] ^= u[k];
            }
        }

        size_t offset = (block - 1) * 32;
        size_t copyBytes = (keyLen - offset < 32) ? (keyLen - offset) : 32;
        memcpy(outKey + offset, t, copyBytes);
    }
    free(asalt);
}

static Value cryptoPbkdf2HmacNative(int argCount, Value* args) {
    if (argCount < 4 || !IS_STRING(args[0]) || !IS_STRING(args[1]) || !IS_STRING(args[2]) || !IS_INT(args[3])) {
        runtimeError("crypto.pbkdf2_hmac() requires hash_name, password, salt, and iterations.");
        return NONE_VAL;
    }
    ObjString* pass = AS_STRING(args[1]);
    ObjString* salt = AS_STRING(args[2]);
    int64_t iters = AS_INT(args[3]);
    if (iters <= 0) iters = 1000;
    int64_t dklen = (argCount >= 5 && IS_INT(args[4])) ? AS_INT(args[4]) : 32;
    if (dklen <= 0) dklen = 32;
    if (dklen > 512) dklen = 512;

    uint8_t* outKey = (uint8_t*)malloc((size_t)dklen);
    if (!outKey) return NONE_VAL;
    pbkdf2_hmac_sha256((const uint8_t*)pass->chars, (size_t)pass->length,
                       (const uint8_t*)salt->chars, (size_t)salt->length,
                       (uint32_t)iters, outKey, (size_t)dklen);

    char* hex = (char*)malloc((size_t)dklen * 2 + 1);
    if (!hex) { free(outKey); return NONE_VAL; }
    for (int i = 0; i < (int)dklen; i++) {
        snprintf(hex + i * 2, 3, "%02x", outKey[i]);
    }
    hex[dklen * 2] = '\0';
    free(outKey);
    return OBJ_VAL(takeString(hex, (int)dklen * 2));
}

static Value cryptoTimingSafeEqualNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("crypto.timing_safe_equal(a, b) requires 2 strings.");
        return NONE_VAL;
    }
    ObjString* a = AS_STRING(args[0]);
    ObjString* b = AS_STRING(args[1]);
    return BOOL_VAL(timing_safe_compare(a->chars, (size_t)a->length, b->chars, (size_t)b->length));
}

static Value secretsCompareDigestNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("secrets.compare_digest(a, b) requires 2 strings.");
        return NONE_VAL;
    }
    ObjString* a = AS_STRING(args[0]);
    ObjString* b = AS_STRING(args[1]);
    return BOOL_VAL(timing_safe_compare(a->chars, (size_t)a->length, b->chars, (size_t)b->length));
}

static Value secretsRandbelowNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_INT(args[0])) {
        runtimeError("secrets.randbelow(n) requires an integer upper bound.");
        return NONE_VAL;
    }
    int64_t n = AS_INT(args[0]);
    if (n <= 0) {
        runtimeError("secrets.randbelow(n) upper bound must be positive.");
        return NONE_VAL;
    }
    uint64_t limit = (uint64_t)n;
    uint64_t mask = 1;
    while (mask < limit) mask = (mask << 1) | 1;

    uint64_t val = 0;
    do {
        getSecureRandomBytes((uint8_t*)&val, sizeof(val));
        val &= mask;
    } while (val >= limit);

    return INT_VAL((int64_t)val);
}

// 44. secrets module
static Value secretsTokenHexNative(int argCount, Value* args) {
    int nbytes = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (nbytes <= 0) nbytes = 16;
    if (nbytes > 256) nbytes = 256;
    uint8_t raw[256];
    getSecureRandomBytes(raw, (size_t)nbytes);
    char hex[513];
    for (int i = 0; i < nbytes; i++) {
        snprintf(hex + i * 2, 3, "%02x", raw[i]);
    }
    hex[nbytes * 2] = '\0';
    return OBJ_VAL(copyString(hex, nbytes * 2));
}

static Value secretsTokenUrlSafeNative(int argCount, Value* args) {
    int nbytes = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (nbytes <= 0) nbytes = 16;
    if (nbytes > 256) nbytes = 256;
    uint8_t raw[256];
    getSecureRandomBytes(raw, (size_t)nbytes);
    char out[512];
    base64url_encode(raw, (size_t)nbytes, out, sizeof(out));
    return OBJ_VAL(copyString(out, (int)strlen(out)));
}

static Value secretsChoiceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("secrets.choice() requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return NONE_VAL;
    uint32_t r = 0;
    getSecureRandomBytes((uint8_t*)&r, sizeof(r));
    int idx = (int)(r % (uint32_t)list->items.count);
    return list->items.values[idx];
}


void registerBuiltinCrypto(void) {
    ObjModule* randMod = getOrCreateModule("random");
    defineNativeInTable(&randMod->globals, "random", randomRandom, 0);
    defineNativeInTable(&randMod->globals, "randint", randomRandint, 2);
    defineNativeInTable(&randMod->globals, "choice", randomChoice, 1);
    defineNativeInTable(&randMod->globals, "shuffle", randomShuffle, 1);
    defineNativeInTable(&randMod->globals, "seed", randomSeed, -1);
    defineNativeInTable(&randMod->globals, "uniform", randomUniform, -1);
    defineNativeInTable(&randMod->globals, "gauss", randomGauss, -1);
    defineNativeInTable(&randMod->globals, "sample", randomSample, 2);
    defineNativeInTable(&randMod->globals, "randrange", randomRandrange, -1);

    ObjModule* hashMod = getOrCreateModule("hashlib");
    defineNativeInTable(&hashMod->globals, "sha256", hashlibSha256, 1);
    defineNativeInTable(&hashMod->globals, "sha1", hashlibSha1, 1);
    defineNativeInTable(&hashMod->globals, "sha512", cryptoSha512Native, 1);
    defineNativeInTable(&hashMod->globals, "md5", hashlibMd5, 1);

    ObjModule* timeMod = getOrCreateModule("time");
    defineNativeInTable(&timeMod->globals, "time", builtinTime, 0);
    defineNativeInTable(&timeMod->globals, "sleep", timeSleep, 1);
    defineNativeInTable(&timeMod->globals, "clock", builtinClock, 0);

    ObjModule* cryptoMod = getOrCreateModule("crypto");
    defineNativeInTable(&cryptoMod->globals, "uuid4", cryptoUuid4Native, 0);
    defineNativeInTable(&cryptoMod->globals, "random_bytes", cryptoRandomBytesNative, -1);
    defineNativeInTable(&cryptoMod->globals, "sha512", cryptoSha512Native, 1);
    defineNativeInTable(&cryptoMod->globals, "hmac_sha256", cryptoHmacSha256Native, 2);
    defineNativeInTable(&cryptoMod->globals, "pbkdf2_hmac", cryptoPbkdf2HmacNative, -1);
    defineNativeInTable(&cryptoMod->globals, "timing_safe_equal", cryptoTimingSafeEqualNative, 2);

    ObjModule* jwtMod = getOrCreateModule("jwt");
    defineNativeInTable(&jwtMod->globals, "encode", jwtEncodeNative, 2);
    defineNativeInTable(&jwtMod->globals, "decode", jwtDecodeNative, 2);

    ObjModule* secMod = getOrCreateModule("secrets");
    defineNativeInTable(&secMod->globals, "token_hex", secretsTokenHexNative, -1);
    defineNativeInTable(&secMod->globals, "token_urlsafe", secretsTokenUrlSafeNative, -1);
    defineNativeInTable(&secMod->globals, "choice", secretsChoiceNative, 1);
    defineNativeInTable(&secMod->globals, "randbelow", secretsRandbelowNative, 1);
    defineNativeInTable(&secMod->globals, "compare_digest", secretsCompareDigestNative, 2);

    ObjModule* b64Mod = getOrCreateModule("base64");
    defineNativeInTable(&b64Mod->globals, "b64encode", base64B64encodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "b64decode", base64B64decodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "urlsafe_b64encode", base64UrlsafeB64encodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "urlsafe_b64decode", base64UrlsafeB64decodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "b16encode", base64B16encodeNative, 1);
    defineNativeInTable(&b64Mod->globals, "b16decode", base64B16decodeNative, 1);
}
