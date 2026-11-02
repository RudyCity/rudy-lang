/* Portable POSIX first-party LFM3 worker smoke.
 * Stub functions are deterministic *test doubles* for scheduling,
 * fail-closed publication and tie semantics. These do not certify real GGUF math.
 * Build Linux/WSL: gcc -std=c11 -O2 -Wall -Wextra -Werror -pthread
 *   -Iinclude src/ai/native/cpu/lfm3_matvec.c src/ai/native/lfm3_sampling.c
 *   tools/ai/lfm3_posix_parallel_smoke.c -lm -o build/lfm3_posix_parallel_smoke
 */
#include "rudy/ai/native/cpu/lfm3_matvec.h"
#include "rudy/ai/native/lfm3_sampling.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fail_row = -1;
static int fail_token = -1;

/* Deterministic stub ONLY: ensures all row indices and output slices were visited. */
bool rudy_native_tensor_view_row_dot_f32(const RudyNativeTensorView* weight,
                                          uint64_t row, const float* hidden,
                                          size_t hidden_capacity, float* out) {
    if (!weight || !hidden || !out || hidden_capacity != 4u ||
        (int)row == fail_row) return false;
    *out = (float)row + hidden[row % hidden_capacity] * 0.25f;
    return true;
}
bool rudy_native_compute_logit(const RudyNativeModelBinding* binding,
                               const float* hidden, uint64_t token,
                               float* out) {
    if (!binding || !hidden || !out || (int)token == fail_token) return false;
    *out = token == 777u ? 100.0f : -(float)token;
    return true;
}

int main(void) {
    RudyNativeTensorDesc desc = {0};
    desc.n_dims = 2u; desc.dims[0] = 4u; desc.dims[1] = 64u;
    RudyNativeTensorView view = {0};
    view.desc = &desc; view.is_valid = true;
    float input[4] = {2.0f, 4.0f, 6.0f, 8.0f};
    float reference[64] = {0}, actual[64] = {0};

    /* Posix threads share only immutable weight + input, partitioning disjoint rows. */
    assert(rudy_lfm3_matvec_f32_checked(&view, input, 4, reference, 64, 1u));
    for (unsigned workers=2; workers<=8; workers*=2) {
        for (size_t row=0;row<64;++row) actual[row] = -123.0f;
        assert(rudy_lfm3_matvec_f32_checked(&view,input,4,actual,64,workers));
        assert(memcmp(actual,reference,sizeof(reference))==0);
    }
    fail_row=57;
    for (size_t row=0;row<64;++row) actual[row] = -123.0f;
    assert(!rudy_lfm3_matvec_f32_checked(&view,input,4,actual,64,8u));
    for (size_t row=0;row<64;++row) assert(actual[row]==-123.0f);
    fail_row=-1;
    assert(!rudy_lfm3_matvec_f32_checked(&view,input,4,actual,64,9u));
    assert(!rudy_lfm3_matvec_f32_checked(&view,input,3,actual,64,4u));
    printf("[PASS] POSIX 1/2/4/8 matvec exact output, bounds and failure atomicity\n");

    RudyLFM3ModelDescriptor model = {0};
    model.is_fully_validated = true;
    model.lifecycle_state = RUDY_LFM3_STATE_LOADED;
    model.base.is_tensor_bound = true;
    model.base.embedding_dim = RUDY_LFM3_EMBEDDING_DIM;
    model.base.vocab_size = RUDY_LFM3_VOCAB_SIZE;
    model.base.has_tied_lm_head = true;
    model.base.output_view.is_valid = true;
    float norm[RUDY_LFM3_EMBEDDING_DIM] = {0};
    for (uint32_t workers=1u; workers<=8u; workers*=2u) {
        uint64_t token=UINT64_MAX;
        float score=-999.0f;
        assert(rudy_lfm3_greedy_top1_workers(&model,norm,&token,&score,workers));
        assert(token==777u && score==100.f);
    }
    fail_token=115001;
    uint64_t token=UINT64_MAX;
    float score=-999.0f;
    assert(!rudy_lfm3_greedy_top1_workers(&model,norm,&token,&score,8u));
    assert(token==UINT64_MAX && score==-999.0f);
    fail_token=-1;
    assert(!rudy_lfm3_greedy_top1_workers(&model,norm,&token,&score,0u));
    printf("[PASS] POSIX 1/2/4/8 full-vocab sampling exact argmax, failure atomicity\n");
    return 0;
}
