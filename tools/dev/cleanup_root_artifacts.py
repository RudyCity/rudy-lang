#!/usr/bin/env python3
"""Archive *untracked* generated root artifacts without deleting user data.

Dry-run by default. --apply moves only allowlisted files/directories into
build/_local/root-artifacts/, keeping all bytes. Never moves tracked files,
source trees, model directories, Git config, or required top-level configs.

Usage:
    python tools/dev/cleanup_root_artifacts.py
    python tools/dev/cleanup_root_artifacts.py --apply
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "build" / "_local" / "root-artifacts"

FILE_GROUPS = {
    "logs": ("*.log", "*.stackdump"),
    "temp": ("rudy_tmp_*.tmp", "rudy_tmp_*.rmdl", "test_autoheal_tmp.rmdl"),
    "generated-models": ("test_*.rmdl",),
    "binaries": ("rudy.exe", "rudy_cuda.dll"),
    "local-state": ("rudy.lock", ".rudy_history"),
}
DIR_GROUPS = {
    "generated-directories": ("rudy_glob_test_tmp",),
    "legacy-builds": ("build_t*stress",),
}


def tracked_paths() -> set[str]:
    data = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached"], cwd=ROOT
    )
    return {x.decode("utf-8", "surrogateescape").replace("\\", "/")
            for x in data.split(b"\0") if x}


def is_tracked(rel: str, tracked: set[str]) -> bool:
    return rel in tracked or any(s.startswith(rel + "/") for s in tracked)


def classify(p: Path, tracked: set[str]) -> str | None:
    # NUL is a Windows device name. Never open/remove it through a normal
    # path. It is ignored by Git and needs device-path cleanup separately.
    if p.name.upper() in {"NUL", "CON", "AUX", "PRN"}:
        return None
    if p.is_symlink() or is_tracked(p.name, tracked):
        return None
    categories = DIR_GROUPS if p.is_dir() else FILE_GROUPS if p.is_file() else {}
    for group, patterns in categories.items():
        if any(fnmatch.fnmatchcase(p.name, pat) for pat in patterns):
            return group
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="move allowlisted untracked artifacts to build/_local")
    args = parser.parse_args()
    tracked = tracked_paths()
    candidates = [(p, group) for p in ROOT.iterdir()
                  if (group := classify(p, tracked)) is not None]
    candidates.sort(key=lambda item: item[0].name.lower())
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "applied": args.apply,
        "repository": str(ROOT),
        "destination": str(DEST),
        "artifacts": [],
    }
    for p, group in candidates:
        target = DEST / group / p.name
        status = "dry-run"
        if args.apply:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                # Never overwrite a previous snapshot.
                suffix = 1
                while (target.parent / f"{p.name}.archive-{suffix}").exists():
                    suffix += 1
                target = target.parent / f"{p.name}.archive-{suffix}"
            try:
                shutil.move(str(p), str(target))
                status = "archived"
            except OSError as exc:
                status = f"ERROR {type(exc).__name__}: {exc}"
        manifest["artifacts"].append({
            "source": p.name, "group": group,
            "target": str(target.relative_to(ROOT)),
            "status": status,
        })
    errors = [x for x in manifest["artifacts"]
              if x["status"].startswith("ERROR")]
    print(json.dumps({
        "mode": "apply" if args.apply else "dry-run",
        "candidates": len(candidates),
        "archived": sum(x["status"] == "archived" for x in manifest["artifacts"]),
        "errors": len(errors),
        "by_group": {g: sum(x["group"] == g for x in manifest["artifacts"])
                     for g in set(x["group"] for x in manifest["artifacts"])},
    }, indent=2, sort_keys=True))
    if args.apply:
        DEST.mkdir(parents=True, exist_ok=True)
        (DEST / "archive-manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
