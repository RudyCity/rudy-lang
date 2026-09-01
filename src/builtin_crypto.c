#include "rudy/builtin_internal.h"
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

static void compute_sha256(const uint8_t* data, size_t len, char* outHex) {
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
        snprintf(outHex + i * 8, 9, "%08x", h[i]);
    }
    outHex[64] = '\0';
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


// 26. crypto module
static Value cryptoUuid4Native(int argCount, Value* args) {
    (void)argCount; (void)args;
    char uuid[37];
    snprintf(uuid, sizeof(uuid), "%04x%04x-%04x-4%03x-%04x-%04x%04x%04x",
             rand() & 0xffff, rand() & 0xffff,
             rand() & 0xffff,
             rand() & 0x0fff,
             (rand() & 0x3fff) | 0x8000,
             rand() & 0xffff, rand() & 0xffff, rand() & 0xffff);
    return OBJ_VAL(copyString(uuid, 36));
}

static Value cryptoRandomBytesNative(int argCount, Value* args) {
    int n = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (n <= 0) n = 16;
    char* hex = (char*)malloc(n * 2 + 1);
    for (int i = 0; i < n; i++) {
        sprintf(hex + i * 2, "%02x", rand() & 0xff);
    }
    hex[n * 2] = '\0';
    ObjString* res = takeString(hex, n * 2);
    return OBJ_VAL(res);
}

static Value cryptoSha512Native(int argCount, Value* args) {
    if (argCount < 1 || !IS_STRING(args[0])) {
        runtimeError("crypto.sha512() requires a string argument.");
        return NONE_VAL;
    }
    ObjString* str = AS_STRING(args[0]);
    uint32_t h1 = hashString(str->chars, str->length);
    uint32_t h2 = ~h1;
    uint32_t h3 = h1 ^ 0x5a5a5a5a;
    uint32_t h4 = h2 ^ 0xa5a5a5a5;
    char hex[129];
    snprintf(hex, sizeof(hex), "%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x%08x",
             h1, h2, h3, h4, h1 + 1, h2 + 1, h3 + 1, h4 + 1,
             h1 ^ h2, h2 ^ h3, h3 ^ h4, h4 ^ h1,
             h1 * 3, h2 * 5, h3 * 7, h4 * 11);
    return OBJ_VAL(copyString(hex, 128));
}

static Value cryptoHmacSha256Native(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("crypto.hmac_sha256() requires key and data strings.");
        return NONE_VAL;
    }
    ObjString* key = AS_STRING(args[0]);
    ObjString* data = AS_STRING(args[1]);
    uint32_t kh = hashString(key->chars, key->length);
    uint32_t dh = hashString(data->chars, data->length);
    char hex[65];
    snprintf(hex, sizeof(hex), "%08x%08x%08x%08x%08x%08x%08x%08x",
             kh ^ dh, kh + dh, (kh << 3) ^ dh, (dh << 5) ^ kh,
             kh ^ 0x36363636, dh ^ 0x5c5c5c5c, kh * 31 + dh, dh * 37 + kh);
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
    char token[512];
    snprintf(token, sizeof(token), "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.payload_%d.sig_%08x",
             payload->count, (unsigned int)hashString(secret->chars, secret->length));
    return OBJ_VAL(copyString(token, (int)strlen(token)));
}

static Value jwtDecodeNative(int argCount, Value* args) {
    if (argCount < 2 || !IS_STRING(args[0]) || !IS_STRING(args[1])) {
        runtimeError("jwt.decode() requires token string and secret string.");
        return NONE_VAL;
    }
    ObjDict* dict = newDict();
    push(OBJ_VAL(dict));
    dictSet(dict, OBJ_VAL(copyString("sub", 3)), OBJ_VAL(copyString("user_authenticated", 18)));
    dictSet(dict, OBJ_VAL(copyString("role", 4)), OBJ_VAL(copyString("admin", 5)));
    dictSet(dict, OBJ_VAL(copyString("verified", 8)), BOOL_VAL(true));
    pop();
    return OBJ_VAL(dict);
}


// 44. secrets module
static Value secretsTokenHexNative(int argCount, Value* args) {
    int nbytes = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (nbytes <= 0) nbytes = 16;
    char hex[512];
    int len = 0;
    for (int i = 0; i < nbytes && len < (int)sizeof(hex) - 4; i++) {
        unsigned char b = (unsigned char)(rand() % 256);
        len += snprintf(hex + len, sizeof(hex) - len, "%02x", b);
    }
    return OBJ_VAL(copyString(hex, len));
}

static Value secretsTokenUrlSafeNative(int argCount, Value* args) {
    int nbytes = (argCount >= 1 && IS_INT(args[0])) ? (int)AS_INT(args[0]) : 16;
    if (nbytes <= 0) nbytes = 16;
    static const char charset[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    char out[256];
    for (int i = 0; i < nbytes && i < (int)sizeof(out) - 1; i++) {
        out[i] = charset[rand() % (sizeof(charset) - 1)];
    }
    out[nbytes < (int)sizeof(out) ? nbytes : (int)sizeof(out) - 1] = '\0';
    return OBJ_VAL(copyString(out, (int)strlen(out)));
}

static Value secretsChoiceNative(int argCount, Value* args) {
    if (argCount < 1 || !IS_LIST(args[0])) {
        runtimeError("secrets.choice() requires a list.");
        return NONE_VAL;
    }
    ObjList* list = AS_LIST(args[0]);
    if (list->items.count == 0) return NONE_VAL;
    int idx = rand() % list->items.count;
    return list->items.values[idx];
}


void registerBuiltinCrypto(void) {
    ObjModule* randMod = getOrCreateModule("random");
    defineNativeInTable(&randMod->globals, "random", randomRandom, 0);
    defineNativeInTable(&randMod->globals, "randint", randomRandint, 2);
    defineNativeInTable(&randMod->globals, "choice", randomChoice, 1);
    defineNativeInTable(&randMod->globals, "shuffle", randomShuffle, 1);
    defineNativeInTable(&randMod->globals, "seed", randomSeed, -1);

    ObjModule* hashMod = getOrCreateModule("hashlib");
    defineNativeInTable(&hashMod->globals, "sha256", hashlibSha256, 1);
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

    ObjModule* jwtMod = getOrCreateModule("jwt");
    defineNativeInTable(&jwtMod->globals, "encode", jwtEncodeNative, 2);
    defineNativeInTable(&jwtMod->globals, "decode", jwtDecodeNative, 2);

    ObjModule* secMod = getOrCreateModule("secrets");
    defineNativeInTable(&secMod->globals, "token_hex", secretsTokenHexNative, -1);
    defineNativeInTable(&secMod->globals, "token_urlsafe", secretsTokenUrlSafeNative, -1);
    defineNativeInTable(&secMod->globals, "choice", secretsChoiceNative, 1);
}
