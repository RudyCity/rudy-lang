#include "rudy/ai/native/lfm3.h"
#include "rudy/ai/native/lfm3_chat.h"
#include "rudy/ai/native/lfm3_forward.h"
#include "rudy/ai/native/tokenizer.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PROMPT_CAP 512u
#define MAX_OUT 128u
#define MAX_LINE 8192u
#define TEXT_CAP RUDY_LFM3_CHAT_MAX_OUTPUT_BYTES

static double now_s(void) {
#ifdef _WIN32
    return (double)clock() / (double)CLOCKS_PER_SEC;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#endif
}

static void print_hex(const unsigned char* p, size_t n) {
    static const char h[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        putchar(h[p[i] >> 4]);
        putchar(h[p[i] & 15u]);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL.gguf MAX_NEW_1_TO_128\n", argv[0]);
        return 2;
    }
    char* end = NULL;
    unsigned long parsed = strtoul(argv[2], &end, 10);
    if (!end || *end || parsed < 1ul || parsed > MAX_OUT) {
        fprintf(stderr, "invalid max_new\n");
        return 2;
    }
    const uint32_t max_new = (uint32_t)parsed;

    RudyLFM3ModelDescriptor* model = calloc(1, sizeof(*model));
    RudyNativeTokenizer* tok = calloc(1, sizeof(*tok));
    RudyLFM3ForwardSession* session = calloc(1, sizeof(*session));
    if (!model || !tok || !session) return 3;

    int rc = 0;
    rudy_lfm3_descriptor_init(model);
    const double load_start = now_s();
    if (!rudy_lfm3_descriptor_load(argv[1], model)) { rc = 4; goto cleanup; }
    if (!rudy_lfm3_tokenizer_load_descriptor(model, tok)) { rc = 5; goto cleanup; }

    size_t cache_bytes = 0;
    const uint32_t session_capacity = PROMPT_CAP + MAX_OUT;
    if (!rudy_lfm3_forward_required_cache_bytes(session_capacity, &cache_bytes) ||
        !rudy_lfm3_forward_session_init(session, model, session_capacity, cache_bytes)) {
        rc = 6; goto cleanup;
    }
    printf("READY model_load_seconds=%.3f cache_budget_bytes=%zu max_new=%u\n",
           now_s() - load_start, cache_bytes, max_new);
    fflush(stdout);

    const char* system_text = getenv("RUDY_E33F_SYSTEM_TEXT");
    if (system_text && strlen(system_text) > RUDY_LFM3_CHAT_MAX_INPUT_BYTES) {
        fprintf(stderr, "SYSTEM_BOUNDS\n"); rc = 13; goto cleanup;
    }

    char line[MAX_LINE + 2];
    unsigned served = 0;
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        if (!len) continue;
        if (line[len - 1] != '\n' && !feof(stdin)) {
            fprintf(stderr, "LINE_OVERFLOW\n"); rc = 7; break;
        }
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (!strcmp(line, "QUIT")) break;
        char* tab = strchr(line, '\t');
        if (!tab || tab == line || !tab[1]) {
            fprintf(stderr, "BAD_INPUT\n"); rc = 8; break;
        }
        *tab = '\0';
        const char* id = line;
        const char* user = tab + 1;
        if (strlen(id) > 120u || strlen(user) > RUDY_LFM3_CHAT_MAX_INPUT_BYTES) {
            fprintf(stderr, "INPUT_BOUNDS\n"); rc = 8; break;
        }

        if (!rudy_lfm3_forward_session_reset(session) || session->next_token != 0u) {
            fprintf(stderr, "RESET_FAILED id=%s\n", id); rc = 9; break;
        }

        uint64_t prompt[PROMPT_CAP] = {0};
        size_t prompt_count = 0;
        if (!rudy_lfm3_chat_encode_user_prompt(tok, system_text, user, false,
                                               prompt, PROMPT_CAP, &prompt_count) ||
            prompt_count == 0u || prompt_count + max_new > session_capacity) {
            fprintf(stderr, "PROMPT_FAILED id=%s\n", id); rc = 10; break;
        }

        uint64_t out_ids[MAX_OUT] = {0};
        float logits[MAX_OUT] = {0};
        size_t out_count = 0;
        const double start = now_s();
        if (!rudy_lfm3_generate_greedy_ids(session, prompt, prompt_count, max_new, true,
                                           out_ids, logits, MAX_OUT, &out_count)) {
            fprintf(stderr, "GENERATE_FAILED id=%s\n", id); rc = 11; break;
        }
        char text[TEXT_CAP];
        memset(text, 0, sizeof(text));
        size_t text_bytes = 0;
        if (!rudy_lfm3_chat_decode_ids(tok, out_ids, out_count, true,
                                       text, sizeof(text), &text_bytes)) {
            fprintf(stderr, "DECODE_FAILED id=%s\n", id); rc = 12; break;
        }
        const int eos = out_count > 0u && out_ids[out_count - 1u] == 124900u;
        printf("RESULT\t%s\tinput_tokens=%zu\toutput_tokens=%zu\teos=%d\tseconds=%.3f\ttext_hex=",
               id, prompt_count, out_count, eos, now_s() - start);
        print_hex((const unsigned char*)text, text_bytes);
        putchar('\n');
        fflush(stdout);
        ++served;
    }

    if (!rc) {
        printf("EXIT_OK served=%u model_loads=1\n", served);
        fflush(stdout);
    }

cleanup:
    if (session) rudy_lfm3_forward_session_free(session);
    if (tok) rudy_native_tokenizer_free(tok);
    if (model) rudy_lfm3_descriptor_free(model);
    free(session); free(tok); free(model);
    return rc;
}
