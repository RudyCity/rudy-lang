# Rudy Lang — RML22 Windows user-global CLI install verification

**Tanggal:** 2026-11-03. **Scope:** Windows x64 current-user PATH, not machine-wide admin install.

- Fresh isolated Release build: `build/rml22-global-install/win-release/rudy.exe`.
- CLI version: `Rudy 7.256.1 (Windows x64)`.
- SHA-256 verified identically for source and three installed binary copies: `983a776d4edb0882710608b30bfb7808ef74407945ce74c4e5a6a61c8c1b58d2`.
- User PATH targets: `%LOCALAPPDATA%\Programs\rudy\rudy.exe`, `%USERPROFILE%\bin\rudy.exe`, `%USERPROFILE%\.local\bin\rudy.exe`.
- Verification from Windows TEMP resolved `C:\Users\USER\bin\rudy.exe`, `rudy --version` exit 0.
- Existing executable backups saved under ignored `build/rml22-global-install/backups/`.
- Full ignored machine-local receipt: `build/rml22-global-install/global-install-verified.json`.

**Boundaries:** Binary built from a dirty shared source tree, and is **not** a signed, clean-source, fully regression-certified production release. This installs core Windows Rudy CLI only, not the native Rust mmBERT trainer or Linux CUDA NVRTC backend. Full encoder 256/512 parity, 432-step GPU replay, peak GPU process memory, driver OOM, clean 232 suites, and Q15 human-gold remain release blockers.

See `docs/plans/2026-11-03-rudy-mmbert-native-end-to-end-tokenizer-sdpa-gpu-completion-plan.md` and `docs/audits/2026-11-03-rudy-rml22-deterministic-cuda-real-linux-training-replay.md`.
