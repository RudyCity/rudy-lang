# CHANGELOG — JADE NextGen v2 (`experiments/jade_nextgen_v2/`)
<!-- Experiment-track changelog. Repo `CHANGELOG.md` induk HANYA saat promosi ke stdlib/src. -->

## [0.1.1] — Self-contained + env helper fix
### Added
- Struktur folder: `vendor/` (+`SOURCES.md`), `tests/`, `docs/`, `tmp/`,
  `logs/.gitignore`, `tmp/.gitignore`; test dipindah ke `tests/`.
- Salinan beku eksternal di `vendor/`: `indonesian_bpe_vocab.json`,
  `adinda_bpe_tokenizer_orig.rdy`.
- `AGENTS.md` §8 (self-contained) + §9 checklist diperbarui.
### Changed
- `jade_tokenizer.rdy`: default vocab dari `vendor/`; override env
  `JADE_V2_VENDOR` via helper `_env()` (`os.getenv`, bukan `os.environ`).
- `qwen_tokenizer.rdy`: path GGUF via `_env("JADE_V2_TEACHER_GGUF", ...)`.
### Fixed
- `os.environ.get` tidak ada di Rudy (`AttributeError`) → helper `_env()`
  dengan `os.getenv` + try/except. Kedua test Tahap 0 lolos lagi (exit 0).

## [0.1.0] — Tahap 0: Tokenizer
### Added
- `qwen_tokenizer.rdy` (utama): bridge live vocab Qwen3.8-27B 248.320 via
  `Bonsai-27B-Q1_0.gguf` (`model.tokenize/detokenize`); roundtrip 6/6 identik,
  kompresi 3.17 chars/token.
- `jade_tokenizer.rdy` (fallback): BPE Indonesia 1280 (porting Adinda
  `bpe_tokenizer.rdy` + `indonesian_bpe_vocab.json`); OOV 0/6; fix bug
  save/load (format list vs dict).
- `stage0_tokenizer_test.rdy`, `stage0b_qwen_tokenizer_test.rdy`: uji OOV,
  roundtrip, kompresi, save/load.
- `AGENTS.md`: standar best-practice/modular/maintainable/scalable, batas
  1000 LOC, workflow experiment-track (commit selalu, versioning folder,
  tanpa bump `RUDY_VERSION` sampai promosi).
### Verified
- `stage0_tokenizer_test.rdy`: OOV 0/6, reload vocab 1280=1280. ✅
- `stage0b_qwen_tokenizer_test.rdy`: roundtrip 6/6 True, kompresi 3.17. ✅
