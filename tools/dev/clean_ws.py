#!/usr/bin/env python3
"""clean_ws.py - remove runtime temp litter from the repo (Grand Plan P1-0).

Patterns are intentionally narrow: only artifacts the Rudy toolchain
provably creates and leaves behind. Test fixtures are never touched.

Known sources (see GRAND_PLAN.md / benchmarks README):
- rudy_tmp_*.tmp            -> tempfile.named_file() in src/stdlib/builtin_stdlib_io.c
                               writes to CWD and never unlinks (deviates from
                               Python's NamedTemporaryFile(delete=True) +
                               OS-temp-dir semantics). TODO(P1): fix the module,
                               not just the symptom.
- *.stackdump               -> git-bash/cygwin crash dumps
- build/_teacher_tmp_*      -> src/ai/ai_retrain_distill.c
- *.serve_tmp_*.rmdl/.gguf  -> src/ai/ai_serving.c ephemeral conversions
"""
import glob
import os
import sys

PATTERNS = [
    "rudy_tmp_*.tmp",
    "*.stackdump",
    "build/_teacher_tmp_*",
    "*.serve_tmp_*.rmdl",
    "*.serve_tmp_*.gguf",
]


def main() -> int:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.chdir(repo)
    removed = 0
    for pat in PATTERNS:
        for p in glob.glob(pat):
            if os.path.isfile(p):
                try:
                    os.remove(p)
                    removed += 1
                    print("removed", p)
                except OSError as e:
                    print("skip  ", p, e, file=sys.stderr)
    print(f"clean_ws: removed {removed} file(s) from {repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
