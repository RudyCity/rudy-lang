# CHANGELOG — JADE NextGen v2 (`experiments/jade_nextgen_v2/`)
<!-- Experiment-track changelog. Parent repo CHANGELOG.md ONLY on promotion to stdlib/src. -->

## [0.1.3] — Vendored Qwen3.8-27B tokenizer files
### Added
- `vendor/qwen38_vocab.json` (6,722,759 bytes, 248,044 entries),
  `vendor/qwen38_merges.txt` (3,353,259 bytes, 247,587 merges),
  `vendor/qwen38_tokenizer.json` (12,809,320 bytes, HF format),
  `vendor/qwen38_tokenizer_config.json` (17,928 bytes, 33 specials);
  `vendor/SOURCES.md` updated with origin/date/size.
- `tests/stage0c_qwen_vendor_verify.rdy`: verifies vendored special-token
  map (33 entries incl. `<|im_start|>`/`<|im_end|>`), live GGUF parity
  (3/3 roundtrips), and on-disk file sizes.
### Verified
- `stage0c_qwen_vendor_verify.rdy`: exit 0, 33 specials, 3/3 roundtrips. PASS
- Honest note: runtime tokenization still uses the live GGUF bridge
  (`qwen_tokenizer.rdy`); vendored JSON/merges are the frozen reference for
  offline inspection and future pure-Rudy BPE without the 3.5GB model.

## [0.1.2] — English only
### Changed
- All folder content translated to English: `AGENTS.md` (new §7 English-only
  rule + checklist item), `README.md`, `CHANGELOG.md`, `SOURCES.md`,
  code headers/comments, `.gitignore` notes.
- Code identifiers already English; test prompts use English fixtures.

## [0.1.1] — Self-contained + env helper fix
### Added
- Folder layout: `vendor/` (+`SOURCES.md`), `tests/`, `docs/`, `tmp/`,
  `logs/.gitignore`, `tmp/.gitignore`; tests moved to `tests/`.
- Frozen external copies in `vendor/`: `indonesian_bpe_vocab.json`,
  `adinda_bpe_tokenizer_orig.rdy`.
- `AGENTS.md` §8 (self-contained) + §9 checklist updated.
### Changed
- `jade_tokenizer.rdy`: default vocab from `vendor/`; `JADE_V2_VENDOR`
  override via `_env()` helper (`os.getenv`, not `os.environ`).
- `qwen_tokenizer.rdy`: GGUF path via `_env("JADE_V2_TEACHER_GGUF", ...)`.
### Fixed
- `os.environ.get` missing in Rudy (`AttributeError`) → `_env()` helper
  with `os.getenv` + try/except. Both Stage 0 tests pass again (exit 0).

## [0.1.0] — Stage 0: tokenizer
### Added
- `qwen_tokenizer.rdy` (primary): live Qwen3.8-27B vocab 248,320 bridge via
  `Bonsai-27B-Q1_0.gguf` (`model.tokenize/detokenize`); 6/6 identical
  roundtrips, 3.17 chars/token compression.
- `jade_tokenizer.rdy` (fallback): Indonesian BPE 1280 (Adinda port
  `bpe_tokenizer.rdy` + `indonesian_bpe_vocab.json`); OOV 0/6; save/load
  format fix (list vs dict).
- `stage0_tokenizer_test.rdy`, `stage0b_qwen_tokenizer_test.rdy`: OOV,
  roundtrip, compression, save/load tests.
- `AGENTS.md`: best-practice/modular/maintainable/scalable standard,
  1000 LOC limit, experiment-track workflow (always commit, folder
  versioning, no `RUDY_VERSION` bump until promotion).
### Verified
- `stage0_tokenizer_test.rdy`: OOV 0/6, vocab reload 1280=1280. PASS
- `stage0b_qwen_tokenizer_test.rdy`: roundtrip 6/6 True, compression 3.17. PASS
