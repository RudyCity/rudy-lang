#ifndef RUDY_WEBGPU_NATIVE_H
#define RUDY_WEBGPU_NATIVE_H

#include "rudy/common.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional real WebGPU backend through wgpu-native (third_party/webgpu).
 * The DLL is resolved at runtime; when it or an adapter is unavailable the
 * callers keep the simulated API in webgpu.c. */

bool wgpuNativeAvailable(void);
const char* wgpuNativeLastError(void);

/* Adapter/device information once initialised. */
bool wgpuNativeInit(void);
const char* wgpuNativeAdapterName(void);
const char* wgpuNativeBackendName(void);

typedef struct WgpuNativeShader WgpuNativeShader;
typedef struct WgpuNativeBuffer WgpuNativeBuffer;

WgpuNativeShader* wgpuNativeCreateShader(const char* wgsl);
void wgpuNativeDestroyShader(WgpuNativeShader* shader);

/* usage: bitmask matching WGPUBufferUsage (1 map-read, 4 copy-src,
 * 8 copy-dst, 0x80 storage). Data may be NULL. */
WgpuNativeBuffer* wgpuNativeCreateBuffer(uint64_t size, uint32_t usage, const void* data);
void wgpuNativeDestroyBuffer(WgpuNativeBuffer* buffer);
bool wgpuNativeWriteBuffer(WgpuNativeBuffer* buffer, const void* data, uint64_t size);

/* Runs `main` from the shader with the buffers bound to @binding 0..n-1. */
bool wgpuNativeDispatch(WgpuNativeShader* shader, WgpuNativeBuffer** buffers, int bufferCount,
                        uint32_t x, uint32_t y, uint32_t z);
/* Reads back the whole buffer (float32 view helpers live in webgpu.c). */
bool wgpuNativeReadBuffer(WgpuNativeBuffer* buffer, void* out, uint64_t size);

#ifdef __cplusplus
}
#endif

#endif /* RUDY_WEBGPU_NATIVE_H */
