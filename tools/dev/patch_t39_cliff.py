#!/usr/bin/env python3
"""patch_t39_cliff.py - P4-4 follow-up: record the cliff.toml repair.

Appends the repair sentence to the already-applied P4-4 entries in
CHANGELOG.md ([Unreleased] Added) and GRAND_PLAN.md (section 7.4 update
note). Idempotent via the 'cliff.toml' repair marker.
"""
import io
import sys


def load(path):
    with io.open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def save(path, text):
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


CLIFF_NOTE_CH = (
    "The shipped `cliff.toml` turned out to be unparseable by git-cliff v2 "
    "- bare inline tables under a top-level `[commit_parsers]` (TOML error "
    "at line 62), invalid `[changelog.changes]` sections, "
    "`features_always_bump_minor = false` contradicting the feat-to-MINOR "
    "policy, and a wrong GitHub owner/repo (`rudy-lang/rudy` vs the real "
    "`RudyCity/rudy-lang`) - which silently disabled every auto-bump and "
    "notes run behind `|| true`; it is rewritten in v2 array-of-tables "
    "syntax (`[[git.commit_parsers]]`, `body` template, correct bump flags, "
    "protect_breaking_commits) and pinned green by the dry-run in "
    "`tools/dev/verify_t39_cliff.sh` (`--bumped-version` v7.257.0 and "
    "`--latest --strip all` both succeed against the real history). "
)

CLIFF_NOTE_GP = (
    " The dry-run also exposed and fixed a broken `cliff.toml` - unparseable "
    "TOML since its landing (bare `[commit_parsers]` tables, invalid "
    "`[changelog.changes]` sections, `features_always_bump_minor = false`, "
    "wrong GitHub owner/repo), which had silently disabled the whole "
    "auto-bump path behind `|| true`; the rewritten v2 config verifies "
    "green (`git cliff --bumped-version` -> v7.257.0, `--latest --strip all` "
    "renders the v7.256.1 section) via `tools/dev/verify_t39_cliff.sh`."
)


def patch_changelog():
    path = "CHANGELOG.md"
    text = load(path)
    eol = "\r\n" if "\r\n" in text else "\n"
    if eol == "\r\n":
        text = text.replace("\r\n", "\n")
    if "unparseable by git-cliff v2" in text:
        print("CHANGELOG.md: cliff note already present (skip)")
        return
    anchor = "Hand-editing `CHANGELOG.md` is reserved"
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"FAIL CHANGELOG: anchor count {n} != 1")
    text = text.replace(anchor, CLIFF_NOTE_CH + anchor, 1)
    if eol == "\r\n":
        text = text.replace("\n", "\r\n")
    save(path, text)
    print("CHANGELOG.md OK")


def patch_grand_plan():
    path = "GRAND_PLAN.md"
    text = load(path)
    eol = "\r\n" if "\r\n" in text else "\n"
    if eol == "\r\n":
        text = text.replace("\r\n", "\n")
    if "also exposed and fixed a broken `cliff.toml`" in text:
        print("GRAND_PLAN.md: cliff note already present (skip)")
        return
    anchor = "the pipeline is in place from this task forward."
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"FAIL GRAND_PLAN: anchor count {n} != 1")
    text = text.replace(anchor, anchor + CLIFF_NOTE_GP, 1)
    if eol == "\r\n":
        text = text.replace("\n", "\r\n")
    save(path, text)
    print("GRAND_PLAN.md OK")


if __name__ == "__main__":
    patch_changelog()
    patch_grand_plan()
    print("PATCH_T39_CLIFF_OK")
