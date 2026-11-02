#include "rudy/ai/native/cpu/lfm3_qk.h"
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <time.h>

typedef struct QKFixture {
    const char *name;
    uint32_t quant_type;
    const uint8_t *packed;
    size_t packed_len;
    const uint32_t *reference_f32_bits;
    double reference_dot_f64;
} QKFixture;
#include "fixtures/lfm3_qk_real_vectors.inc"

/* Fixed real GGUF Q4_K and Q6_K blocks. Use 40k rows across fixtures.
 * For a long row with many blocks, all 256 values are accumulated in double.
 * We time only kernel work. Printed checksum prevents no-op benchmarking. */
int main(void) {
    const unsigned iterations = 250000; /* >=75ms/sample for stable MSVC clock granularity */
    float activation[256];
    for (unsigned i = 0; i < 256; ++i)
        activation[i] = (float)(((int)((i * 17u) % 23u) - 11) / 10.0);
    volatile double checksum = 0.0;
    for (size_t idx=0; idx<K_REAL_FIXTURE_COUNT; ++idx) {
        const QKFixture* f=&k_real_fixtures[idx];
        const clock_t start=clock();
        for (unsigned k=0;k<iterations;++k) {
            float result=0;
            if (!rudy_lfm3_qk_row_dot_checked(
                f->quant_type,f->packed,f->packed_len,
                activation,256,256,&result)) return 3;
            checksum += result;
        }
        const double ms=1000.0 * (double)(clock()-start) / CLOCKS_PER_SEC;
        printf("%s %u iterations: %.6f ms, %.2f ns/element\n",
               f->name, iterations, ms, 1e6*ms/(iterations*256.0));
    }
    printf("checksum=%.9f\n",checksum);
    return isfinite(checksum) ? 0 : 4;
}
