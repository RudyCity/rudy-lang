#include "rudy/ai/native/lfm3_kv_fp16.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
/* Deterministic corpus for independent NumPy float16 oracle. Every output
 * row contains input F32 bits, expected accepted flag and native half bits.
 * This utility performs no reference calculations.
 */
int main(void) {
    uint32_t x=UINT32_C(0x72656479);
    for(unsigned i=0;i<32768u;++i) {
        x^=x<<13u; x^=x>>17u; x^=x<<5u;
        uint32_t bits=x;
        if ((i%4u)==0u)
            bits=(bits&0x80000000u)|((bits>>12u)&0x007fffffu)|
                 (uint32_t)(112+(i%34u))<<23u;
        if ((i%9u)==0u)
            bits=(bits&0x80000000u)|((bits>>13u)&0x007fffffu)|
                 (uint32_t)(90+(i%49u))<<23u;
        float value;
        memcpy(&value,&bits,sizeof(value));
        uint16_t out=0xffffu;
        const int ok=rudy_lfm3_fp16_from_f32(value,&out)?1:0;
        printf("%08x,%d,%04x\n",bits,ok,(unsigned)out);
    }
    return 0;
}
