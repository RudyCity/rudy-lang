#ifndef RUDY_SHA256_H
#define RUDY_SHA256_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void compute_sha256_raw(const uint8_t *data, size_t len, uint8_t out[32]);
void compute_sha256(const uint8_t *data, size_t len, char out_hex[65]);

#ifdef __cplusplus
}
#endif
#endif
