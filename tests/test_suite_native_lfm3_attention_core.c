#ifdef NDEBUG
#error "LFM3 attention numerical oracle must run with C assert() enabled"
#endif
#include "rudy/ai/native/lfm3_attention.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fixtures/lfm3_attention_reference.inc"

static void make_small(unsigned t, float* q, float* k, float* v, float* gates) {
    for (unsigned i = 0; i < 4u * 8u; ++i)
        q[i] = (float)((int)((i + t * 3u) % 17u) - 8) / 16.0f;
    for (unsigned i = 0; i < 2u * 8u; ++i) {
        k[i] = (float)((int)((i * 3u + t * 5u) % 19u) - 9) / 16.0f;
        v[i] = (float)((int)((i * 7u + t * 2u) % 23u) - 11) / 16.0f;
    }
    for (unsigned i = 0; i < 4u; ++i) gates[i] = ((int)i - 2) / 4.0f;
}

static void test_official_arch_rope_policy(void) {
    float head[128];
    for (unsigned i = 0; i < 128u; ++i) head[i] = (float)(i + 1) / 32.0f;
    float original[128];
    memcpy(original, head, sizeof(head));
    assert(rudy_lfm3_attention_apply_rope(head, 128, 7, 1000000.0f,
                                           RUDY_LFM3_ATTENTION_GLOBAL));
    /* Full-global attention rotates the top-frequency half of the dimensions:
     * pairs (j, j+64) only for j=0..31, leaving last 32 in both halves intact. */
    for (unsigned i = 32; i < 64; ++i) {
        assert(head[i] == original[i]);
        assert(head[i + 64] == original[i + 64]);
    }
    assert(fabsf(head[0] - original[0]) > 0.01f);
    memcpy(head, original, sizeof(head));
    assert(rudy_lfm3_attention_apply_rope(head, 128, 7, 10000.0f,
                                           RUDY_LFM3_ATTENTION_SWA));
    assert(head[32] != original[32]);
    assert(head[96] != original[96]);
    assert(!rudy_lfm3_attention_apply_rope(head, 128, UINT64_MAX, 10000.0f,
                                            RUDY_LFM3_ATTENTION_SWA));
    printf("[PASS] full vs partial RoPE checked, unrotated global half\n");
}

static void test_seven_step_python_oracle(RudyLFM3AttentionKind kind,
                                          const float expected[7][32]) {
    RudyLFM3AttentionConfig cfg = {4, 2, 8, kind == RUDY_LFM3_ATTENTION_SWA ? 4u : 7u,
                                  kind == RUDY_LFM3_ATTENTION_SWA ? 4u : 0u,
                                  kind,
                                  kind == RUDY_LFM3_ATTENTION_SWA ? 10000.0f : 1000000.0f};
    RudyLFM3AttentionState state = {0};
    assert(rudy_lfm3_attention_state_init(&state, &cfg, 2048));
    float q[32], k[16], v[16], gate[4], out[32];
    for (unsigned t = 0; t < 7u; ++t) {
        make_small(t, q, k, v, gate);
        assert(rudy_lfm3_attention_step(&state, q, k, v, gate, t, out, 32));
        for (size_t i = 0; i < 32u; ++i) {
            const float tol = 2e-5f * (1.0f + fabsf(expected[t][i]));
            if (!(fabsf(out[i] - expected[t][i]) <= tol)) {
                fprintf(stderr, "ORACLE FAILED mode=%d pos=%u out[%zu]=%.9g expected=%.9g\n",
                        (int)kind, t, i, (double)out[i], (double)expected[t][i]);
                assert(0);
            }
        }
    }
    assert(state.next_position == 7u);
    assert(state.cached_tokens == cfg.capacity);
    /* Fail-closed checks: bad position, corrupt gate, truncated output.
     * All failures must leave the sequence state and output unchanged. */
    const uint64_t prior = state.next_position;
    float preserved[32];
    memcpy(preserved, out, sizeof(out));
    make_small(7, q, k, v, gate);
    assert(!rudy_lfm3_attention_step(&state, q, k, v, gate, 6, out, 32));
    assert(!rudy_lfm3_attention_step(&state, q, k, v, gate, 7, out, 31));
    gate[0] = NAN;
    assert(!rudy_lfm3_attention_step(&state, q, k, v, gate, 7, out, 32));
    assert(state.next_position == prior);
    assert(memcmp(out, preserved, sizeof(out)) == 0);
    assert(rudy_lfm3_attention_state_reset(&state));
    assert(state.next_position == 0 && state.cached_tokens == 0);
    rudy_lfm3_attention_state_free(&state);
    assert(state.key_cache == NULL && state.magic == 0);
    printf("[PASS] mode=%s 7/7 independent Python F32 oracle steps, transactional negatives\n",
           kind == RUDY_LFM3_ATTENTION_SWA ? "SWA" : "global");
}

static void test_real_geometry_swa_wrap(void) {
    RudyLFM3AttentionConfig cfg = {
        RUDY_LFM3_ATTN_HEADS, RUDY_LFM3_ATTN_KV_HEADS,
        RUDY_LFM3_ATTN_HEAD_DIM, RUDY_LFM3_ATTN_SWA_WINDOW,
        RUDY_LFM3_ATTN_SWA_WINDOW, RUDY_LFM3_ATTENTION_SWA, 10000.0f
    };
    RudyLFM3AttentionState state = {0};
    assert(!rudy_lfm3_attention_state_init(&state, &cfg, 128u));
    assert(rudy_lfm3_attention_state_init(&state, &cfg, 2u * 1024u * 1024u));
    static const float q[16u * 128u] = {0};
    static const float k[4u * 128u] = {0};
    float v[4u * 128u], out[16u * 128u], gates[16u] = {0};
    for (unsigned t = 0; t <= 257u; ++t) {
        for (unsigned kh = 0; kh < 4u; ++kh)
            for (unsigned j = 0; j < 128u; ++j)
                v[kh * 128u + j] = ((t % 11u) + kh + (j % 4u)) / 8.0f;
        assert(rudy_lfm3_attention_step(&state, q, k, v, gates, t, out, 2048));
        if (t == 254u || t == 255u || t == 256u || t == 257u) {
            unsigned start = t + 1u > 256u ? t + 1u - 256u : 0u;
            double avg = 0.0;
            for (unsigned p = start; p <= t; ++p)
                avg += (p % 11u) / 8.0;
            avg = 0.5 * avg / (double)(t - start + 1u);
            assert(fabs((double)out[0] - avg) < 1e-5);
            assert(fabs((double)out[4u * 128u] - (avg + 0.5 / 8.0)) < 1e-5);
            printf("[PASS] SWA window t=%u oldest=%u output=%.8g\n",
                   t, start, (double)out[0]);
        }
    }
    assert(state.cached_tokens == 256);
    assert(state.next_position == 258);
    rudy_lfm3_attention_state_free(&state);
}


/* The reset/free contract must scrub only successfully populated slots.
 * Global capacity can be vastly larger than a short live conversation.
 * Caller-visible KV content after reset must match a new empty session. */
static void test_live_kv_reset_and_reuse(void) {
    const RudyLFM3AttentionConfig config={
        4u,2u,8u,64u,0u,RUDY_LFM3_ATTENTION_GLOBAL,1000000.0f
    };
    RudyLFM3AttentionState state={0}, fresh={0};
    assert(rudy_lfm3_attention_state_init(&state,&config,16384u));
    assert(rudy_lfm3_attention_state_init(&fresh,&config,16384u));
    float q[32], k[16], v[16], gate[4], result[32], expected[32];
    for (unsigned t=0;t<7u;++t) {
        make_small(t,q,k,v,gate);
        assert(rudy_lfm3_attention_step(&state,q,k,v,gate,t,result,32u));
    }
    assert(state.cached_tokens==7u);
    assert(state.key_cache[0]!=0.0f);
    assert(state.value_cache[0]!=0.0f);
    assert(rudy_lfm3_attention_state_reset(&state));
    assert(state.cached_tokens==0u && state.next_position==0u);
    for (size_t j=0;j<7u*16u;++j) {
        assert(state.key_cache[j]==0.0f);
        assert(state.value_cache[j]==0.0f);
    }
    for (size_t j=0;j<7u;++j) assert(state.positions[j]==0u);
    make_small(0,q,k,v,gate);
    assert(rudy_lfm3_attention_step(&state,q,k,v,gate,0u,result,32u));
    assert(rudy_lfm3_attention_step(&fresh,q,k,v,gate,0u,expected,32u));
    assert(memcmp(result,expected,sizeof(result))==0);
    /* Invalid live-slot metadata fails reset without mutating valid KV. */
    state.positions[0]=9000u;
    const float saved=state.key_cache[0];
    assert(!rudy_lfm3_attention_state_reset(&state));
    assert(state.next_position==1u && state.key_cache[0]==saved);
    state.positions[0]=0u;
    assert(rudy_lfm3_attention_state_reset(&state));
    rudy_lfm3_attention_state_free(&state);
    rudy_lfm3_attention_state_free(&fresh);
    printf("[PASS] live-slot scrub, empty-sequence reuse and invalid-ring rejection\n");
}

static void test_wrap_reset_and_replay(void) {
    RudyLFM3AttentionConfig cfg={4u,2u,8u,4u,4u,
                                 RUDY_LFM3_ATTENTION_SWA,10000.0f};
    RudyLFM3AttentionState state={0}, fresh={0};
    assert(rudy_lfm3_attention_state_init(&state,&cfg,4096u));
    assert(rudy_lfm3_attention_state_init(&fresh,&cfg,4096u));
    float q[32],k[16],v[16],gate[4],out[32],other[32];
    for (unsigned t=0;t<11;++t) {
        make_small(t,q,k,v,gate);
        assert(rudy_lfm3_attention_step(&state,q,k,v,gate,t,out,32u));
    }
    assert(state.cached_tokens==4 && state.next_position==11u);
    for (unsigned i=0;i<4u;++i) assert(state.positions[i]>=7u);
    assert(rudy_lfm3_attention_state_reset(&state));
    for (unsigned i=0;i<4u;++i) {
        assert(state.positions[i]==0u);
        for (unsigned j=0;j<16u;++j) {
            assert(state.key_cache[i*16+j]==0.0f);
            assert(state.value_cache[i*16+j]==0.0f);
        }
    }
    make_small(0,q,k,v,gate);
    assert(rudy_lfm3_attention_step(&state,q,k,v,gate,0u,out,32u));
    assert(rudy_lfm3_attention_step(&fresh,q,k,v,gate,0u,other,32u));
    assert(memcmp(out,other,sizeof(out))==0);
    rudy_lfm3_attention_state_free(&state);
    rudy_lfm3_attention_state_free(&fresh);
    printf("[PASS] sliding-window ring wrap scrubs and replays identically\n");
}

static void test_capacity_guards(void) {
    RudyLFM3AttentionState s = {0};
    RudyLFM3AttentionConfig bad = {16, 3, 128, 256, 256,
                                   RUDY_LFM3_ATTENTION_SWA, 10000.0f};
    assert(!rudy_lfm3_attention_state_init(&s, &bad, 100000000));
    bad.kv_heads = 4;
    bad.window = 255;
    assert(!rudy_lfm3_attention_state_init(&s, &bad, 100000000));
    bad.window = 256;
    bad.head_dim = 129;
    assert(!rudy_lfm3_attention_state_init(&s, &bad, 100000000));
    bad.head_dim = 128;
    bad.kind = RUDY_LFM3_ATTENTION_GLOBAL;
    bad.window = 0;
    bad.capacity = 262144;
    assert(!rudy_lfm3_attention_state_init(&s, &bad, 4u * 1024u * 1024u));
    assert(s.magic == 0);
    printf("[PASS] bad dimensions, window size, memory admission & oversized global KV\n");
}

int main(void) {
    test_official_arch_rope_policy();
    test_seven_step_python_oracle(RUDY_LFM3_ATTENTION_GLOBAL, k_lfm3_attn_ref_global);
    test_seven_step_python_oracle(RUDY_LFM3_ATTENTION_SWA, k_lfm3_attn_ref_swa);
    test_real_geometry_swa_wrap();
    test_live_kv_reset_and_reuse();
    test_wrap_reset_and_replay();
    test_capacity_guards();
    printf("LFM3 R8-D2A ATTENTION PRIMITIVES: ALL TESTS PASSED\n");
    return 0;
}
