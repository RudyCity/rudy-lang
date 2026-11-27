#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scrub machine-specific data from committed documentation.

Evidence artifacts (docs/audits/**, docs/python-compat/**) were captured on a
developer machine, so they embed absolute paths that leak the local user name,
the on-disk project layout and the model workspace. This tool rewrites those
paths to neutral placeholders and leaves everything else byte-identical.

Idempotent: re-running it changes nothing. JSON files are re-validated after the
rewrite and restored if they no longer parse.

Placeholders
    <HOME>      the OS user profile (C:\\Users\\<name>, /home/<name>, /Users/<name>)
    <REPO>      this repository's checkout
    <MODELS>    the local model workspace (project directory "cika")
    <PROJECT>/  any other checkout under a project directory

Usage:
    python tools/dev/sanitize_sensitive_paths.py [--check]
"""

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mirrors the patterns the audit evidence actually contains; ordered so the
# specific project roots win over the generic one.
REPLACEMENTS = [
    # Windows evidence appears with two to four backslashes depending on how many
    # times a path was embedded in JSON/JSON-in-JSON, so accept any of them.
    (re.compile(r'[A-Za-z]:\\{1,4}Users\\{1,4}[^"\\\s]+'), "<HOME>"),
    (re.compile(r'/mnt/[a-z]/Users/[^"\s]+'), "<HOME>"),
    (re.compile(r'/home/[A-Za-z0-9_.-]+'), "<HOME>"),
    (re.compile(r'/Users/[A-Za-z0-9_.-]+'), "<HOME>"),
    (re.compile(r'[A-Za-z]:\\{1,4}project\\{1,4}rudy-lang'), "<REPO>"),
    (re.compile(r'/mnt/[a-z]/project/rudy-lang'), "<REPO>"),
    (re.compile(r'[A-Za-z]:\\{1,4}project\\{1,4}cika'), "<MODELS>"),
    (re.compile(r'/mnt/[a-z]/project/cika'), "<MODELS>"),
    (re.compile(r'[A-Za-z]:\\{1,4}project\\{1,4}'), "<PROJECT>\\\\"),
    (re.compile(r'/mnt/[a-z]/project/'), "<PROJECT>/"),
]

TARGET_GLOBS = [
    "docs/**/*.json",
    "docs/**/*.md",
    "docs/**/*.txt",
    "docs/**/*.csv",
    "blog/**/*.md",
]

report = {"scanned": 0, "rewritten": [], "json_revalidated": 0, "json_restored": [], "errors": []}


def scrub_text(text):
    total = 0
    for pattern, repl in REPLACEMENTS:
        text, n = pattern.subn(repl, text)
        total += n
    return text, total


def process(path):
    report["scanned"] += 1
    try:
        with open(path, "rb") as fh:
            original = fh.read()
        # A few evidence files carry a UTF-8 BOM; consume it so the JSON check
        # below sees the document, and write plain UTF-8 back.
        text = original.decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        report["errors"].append("%s: %s" % (path, exc))
        return

    scrubbed, hits = scrub_text(text)
    if hits == 0:
        return

    is_json = path.endswith(".json")
    if is_json:
        try:
            json.loads(scrubbed)
        except ValueError as exc:
            report["json_restored"].append("%s: %s" % (path, exc))
            return

    tmp = path + ".sanitize.tmp"
    with open(tmp, "wb") as fh:
        fh.write(scrubbed.encode("utf-8"))
    os.replace(tmp, path)
    report["rewritten"].append({"path": os.path.relpath(path, ROOT), "replacements": hits})
    if is_json:
        report["json_revalidated"] += 1


def main():
    check_only = "--check" in sys.argv[1:]
    for pattern in TARGET_GLOBS:
        for path in sorted(glob.glob(os.path.join(ROOT, *pattern.split("/")), recursive=True)):
            if not os.path.isfile(path):
                continue
            if check_only:
                try:
                    with open(path, "rb") as fh:
                        text = fh.read().decode("utf-8", "replace")
                except OSError:
                    continue
                _, hits = scrub_text(text)
                if hits:
                    report["rewritten"].append({"path": os.path.relpath(path, ROOT), "replacements": hits, "check_only": True})
                report["scanned"] += 1
            else:
                process(path)

    if check_only:
        print("[sanitize] check: %d file(s) would change, %d scanned"
              % (len(report["rewritten"]), report["scanned"]))
        return 1 if report["rewritten"] else 0

    print("[sanitize] scanned=%d rewritten=%d json_revalidated=%d json_restored=%d errors=%d"
          % (report["scanned"], len(report["rewritten"]), report["json_revalidated"],
             len(report["json_restored"]), len(report["errors"])))
    for entry in report["rewritten"][:20]:
        print("    %-70s %d replacement(s)" % (entry["path"], entry["replacements"]))
    if len(report["rewritten"]) > 20:
        print("    ... and %d more" % (len(report["rewritten"]) - 20))
    for entry in report["json_restored"]:
        print("    RESTORED (invalid JSON after scrub): %s" % entry)
    for entry in report["errors"]:
        print("    ERROR: %s" % entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
