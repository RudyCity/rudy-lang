# AGENTS.md — JADE NextGen v2 (`experiments/jade_nextgen_v2/`)

> Mandatory rules for all coding in this experiment folder.
> Aligned with parent repo `AGENTS.md`. On conflict, parent wins for
> `src/`/`include/` changes. All content here must be English (§7).

## 1. Best practice (every code change)

- Portable: `.rdy` runs on Windows `rudy.exe`; no machine absolute paths
  except `*_PATH` constants at file top.
- Radical honesty (repo §1.F): no mock/fake benchmarks. Every number needs
  a real run + log file in `logs/`.
- Reproducible: record seed/config; datasets to `datasets/`, checkpoints
  to `checkpoints/`, logs to `logs/`.
- Error handling: validate inputs, clear messages with file + repro steps.
- Zero regression: each stage has a passing `stageN_*.rdy` test first.

## 2. Modular (one file = one job)

- `qwen_tokenizer.rdy` (unified Qwen3.8-27B 248,320 vocab)
  / `model_v2.rdy` / `qwen_head.rdy` / `train_*.rdy` (later) / `eval_*.rdy` (later)
  / `stageN_*_test.rdy` (verification).
- Shared code in modules, never copy-pasted. No circular imports.

## 3. Maintainability

- Header per file: purpose, source, stage status. Clear names.
- Comments explain why, not what.
- Folder `README.md` synced with stage status; design decisions in `CHANGELOG.md`.

## 4. Scalable

- Tiers: `tiny` (dim 256/4 blocks) → `base` → `large`.
- Stream/chunk big files (C string limit). Live-bridge tokenizer.
- Resume-safe checkpoints for multi-hour runs.

## 5. 1,000-line hard limit per file

- Max 1,000 LOC; split at ~800. Verify with `Measure-Object -Line`.

## 6. Workflow per change (experiment-track)

1. Implement → 2. Run stage test → 3. Update README/CHANGELOG/VERSION →
4. Check LOC → 5. Conventional commit (`feat(experiment-jadev2): ...`).
- Version `0.x.y` in folder (`VERSION`+`CHANGELOG.md`).
- NEVER bump parent `RUDY_VERSION`/repo CHANGELOG/README for pure
  experiment changes. Full 6-step workflow only on promotion.

## 7. English only

- All code, comments, docs, tests, commits in English.
- Indonesian source data in `vendor/`/`datasets/` stays byte-identical;
  only its description is English. Enforced via §9 checklist.

## 8. Self-contained folder

- Anyone cloning must run without the original external data and model directories.
- MUST copy inside: `vendor/` (+`SOURCES.md`), `datasets/`, `docs/`,
  `tests/`, `tmp/`, `logs/`, `checkpoints/`.
- MAY stay outside (too big): 3.5GB GGUF (`JADE_V2_TEACHER_GGUF`), parquet,
  safetensors shards — via `*_PATH` + env override, documented in `docs/`.
- Repo-relative paths only; `.gitignore`: `tmp/`, rerun logs, big `.rmdl`.

## 9. Pre-commit checklist

- [ ] Stage test passes (real output). [ ] LOC ≤ 1000.
- [ ] README/CHANGELOG/VERSION updated. [ ] No `src|include|stdlib` touch.
- [ ] Refs copied to vendor/datasets/docs/tests + SOURCES.md updated.
- [ ] Everything is English. [ ] `git status` clean of junk.
