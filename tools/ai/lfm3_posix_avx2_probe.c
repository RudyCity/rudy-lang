#include "rudy/ai/native/cpu/lfm3_qk_avx2.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    int available = rudy_lfm3_qk_avx2_available() ? 1 : 0;
    const char *off = getenv("RUDY_LFM3_DISABLE_AVX2");
    if (off && strcmp(off, "1") == 0) {
        if (available) return 2;
        puts("POSIX_AVX2_DISABLED_SCALAR_FALLBACK_PASS");
        return 0;
    }
    if (!available) {
        puts("POSIX_AVX2_NOT_AVAILABLE_SAFE_SCALAR_FALLBACK");
        return 0;
    }
    float weights[256], activations[256];
    double oracle=0.0, accelerated=0.0;
    for (unsigned i=0;i<256;i++) {
        weights[i]=(float)((int)(i%37)-18) / 13.0f;
        activations[i]=(float)((int)(i%29)-14) / 17.0f;
        oracle+=(double)weights[i]*(double)activations[i];
    }
    if (!rudy_lfm3_qk_avx2_dot256(weights,activations,&accelerated))
        return 3;
    const double difference=fabs(oracle-accelerated);
    printf("POSIX_AVX2_ON expected=%.17g actual=%.17g abs_diff=%.9g\n",
           oracle,accelerated,difference);
    if (!isfinite(accelerated) || difference>1e-10*(1.0+fabs(oracle)))
        return 4;
    puts("POSIX_AVX2_F64_DOT_PARITY_PASS");
    return 0;
}
