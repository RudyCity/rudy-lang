# Security regression fixtures

Tiny, deliberately hostile containers used by
[`tests/security/p0_regressions.rdy`](../../security/p0_regressions.rdy) and the
CI "ASan + UBSan" job. They are committed (despite the repository-wide
`*.gguf` / `*.safetensors` ignores) because each one is the minimal input that
reproduces a specific defect from the security audit.

Every fixture must be refused with a clear diagnostic, a non-zero exit, and no
leftover output file. The two `valid_*` controls prove the same code paths still
accept legitimate input.

| Fixture | Pins | Expected behaviour |
|---|---|---|
| `bad_tensorcount.gguf` | FIX-01 | `tensor_count = 2^63` is rejected before the tensor table is allocated. Captured from the audit run. |
| `bad_blockcount.gguf` | FIX-02 | `general.block_count = 0xFFFFFFFF` is rejected instead of wrapping `block_count + 2` into a one-element layer table. Captured from the audit run. |
| `gguf_typebytes.gguf` | VAL-03 | `dims[0] = 2^62` with an `F32` tensor; the byte count would wrap `size_t`. Generated. |
| `gguf_short_payload.gguf` | VAL-03 | Declares 16 KiB of weights but the file ends 4 bytes after the header. Generated. |
| `valid_tiny.gguf` | control | Structurally valid single-tensor GGUF; must still convert to RMDL. Generated. |
| `t_9dim.safetensors` | FIX-04 | Rank 9 with 1,024 elements: the shape used to be truncated to 8 slots while the copy length kept the full product. Captured from the audit run. |
| `t_valid_8d.safetensors` | control | Highest supported rank (8) with matching `data_offsets`; must still load. Generated. |
| `rmdl_shape_mismatch.rmdl` | VAL-02 | Declares 4,096 elements on a `[1]` shape: the FP64 stream path sized the tensor from the shape and then read `totalElements` doubles into it. Generated. |
| `rmdl_valid_fp64.rmdl` | control | FP64 tensor whose shape and declared count agree; must still load. Generated. |
| `rpkg_registry/` | VAL-01 | Local registry containing `evil` (an RDYPKG1 entry declaring size `2^64-23`, which wrapped the `off + sz` guard) and `good` (a well-formed package that must still install). Generated. |
| `dryrun/` | FIX-05 | `rudy.config.rdy` in the working directory prints an observable marker. `rudy --dry-run ok.rdy` must not execute it; a normal run must. |
| `shadow/` | B-7 | `json.rdy` sits next to `probe.rdy` which imports the built-in `json`. The local file must never run inside the built-in namespace, and `-I` must also hide `mylib.rdy`. |
| `web_auth_guard.rdy` | B-5 | Drives `web.bearer_auth`/`basic_auth`/`jwt_auth` without secrets (must deny) and the CSRF double-submit pair (must match the cookie). |
| `ip_filter_guard.rdy` | B-5 | `ip_filter` must decide from the peer address: spoofed `X-Forwarded-For` is ignored, unknown peer fails closed, `trust_proxy` opts in. |
| `web_cors_guard.rdy` | B-5 | `web.cors({'origins': [...]})` echoes only allowed origins and omits the header otherwise; the default stays `*`. |

## Regenerating

The generated fixtures are reproducible from source:

```bash
python tests/fixtures/security/generate_fixtures.py
```

The three captured fixtures are kept verbatim from the audit artifacts
(`agents/runner/artifacts/` in the audit run) because they are the exact bytes
that reproduced the defects; the generator intentionally does not rewrite them.

## Running the suite

```bash
RUDY_BIN=./build-asan/rudy ./build-asan/rudy tests/security/p0_regressions.rdy
```

On Windows:

```powershell
$env:RUDY_BIN = "build-sec/Release/rudy.exe"
.\build-sec\Release\rudy.exe tests/security/p0_regressions.rdy
```

The driver writes its scratch conversions to `security-test-output/` in the
current working directory (git-ignored) and removes them as it goes.
