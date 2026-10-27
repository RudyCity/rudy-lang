#!/usr/bin/env python3
"""verify_t39_release.py - structural verification for P4-4 (Task 39).

Checks, without any network:
  1. docs/versioning.md exists and carries the required sections.
  2. version-bump.yml: push->master trigger present; concurrency group.
  3. release.yml: fetch-depth 0 + fetch-tags on publish checkout; tag
     resolve step; git-cliff install pinned 2.13.1; NOTES.md generated;
     gh release create/edit both use --notes-file.
  4. ci.yml: trigger [master, main, 'release/**'] on push+pull_request;
     tier extract lists exactly the 8 T1/T2 path groups; gate step with
     COVERAGE_FLOOR; tier codecov flags t1-core,t2-ai; original codecov
     step untouched.
  5. CHANGELOG.md: the P4-4 entry sits in [Unreleased] under Added and
     precedes the fuzz/leak_driver bullet; no duplicate entry.
  6. GRAND_PLAN.md: the Task 39 LANDED note follows the P4-4 acceptance
     line; the P4-4 heading exists exactly once.
  7. docs/showcase.md: versioning section links docs/versioning.md.
  8. Optional: PyYAML parse of the three workflows when importable.

Prints VERIFY_T39_OK on success; exits 1 otherwise.
"""
import io
import re
import sys

FAILS = []
OKS = []


def load(path):
    with io.open(path, "r", encoding="utf-8") as f:
        return f.read()


def check(label, cond, detail=""):
    if cond:
        OKS.append(label)
        print(f"  [ok] {label}")
    else:
        FAILS.append(label)
        print(f"  [FAIL] {label} {detail}")


print("== 1. docs/versioning.md")
try:
    ver = load("docs/versioning.md")
    check("versioning.md exists (>8KB)", len(ver) > 8000, f"len={len(ver)}")
    for sec in [
        "## 1. Version scheme",
        "## 2. Version selection",
        "## 3. Compatibility contract per tier",
        "## 4. The zero-manual-edit changelog pipeline",
        "## 5. Stable branches (`release/7.x`)",
        "## 6. Coverage gate, tier-scoped",
        "## 7. Release checklist",
        "## 8. Workflow map",
    ]:
        check(f"section {sec!r}", sec in ver)
    check("RFC + MAJOR contract stated",
          "RFC + MAJOR bump" in ver)
    check("coverage floor ratchet stated", "COVERAGE_FLOOR" in ver)
except OSError as e:
    check("versioning.md readable", False, str(e))

print("== 2. version-bump.yml")
vb = load(".github/workflows/version-bump.yml")
check("push -> master trigger", re.search(r"push:\s*\n\s*branches:\s*\n\s*- master", vb) is not None)
check("concurrency group", "group: version-bump" in vb)
check("cancel-in-progress: false", "cancel-in-progress: false" in vb)
check("weekly cron kept", 'cron: "0 9 * * 1"' in vb)
check("cliff bumped-version kept", "--bumped-version" in vb)

print("== 3. release.yml")
rl = load(".github/workflows/release.yml")
check("publish checkout fetch-depth 0", "fetch-depth: 0" in rl)
check("publish checkout fetch-tags", "fetch-tags: true" in rl)
check("tag resolve step", "Resolve release tag" in rl)
check("git-cliff pinned 2.13.1", 'CLIFF_VERSION="2.13.1"' in rl)
check("notes via --latest --strip all", "--latest --strip all" in rl)
check("NOTES.md fallback exists", "What's changed" in rl)
check("gh release create uses notes-file",
      'gh release create "$TAG_NAME"' in rl and "--notes-file NOTES.md" in rl)
check("gh release edit uses notes-file",
      "gh release edit \"$TAG_NAME\" --notes-file NOTES.md" in rl)
check("hash-first checksums kept",
      "grep -v '^SHA256SUMS.txt$'" in rl)

print("== 4. ci.yml")
ci = load(".github/workflows/ci.yml")
check("no corrupt branch filter",
      "aster, main" not in ci.replace("master, main", ""))
trig = ci.count("branches: [master, main, 'release/**']")
check("release/** on push + pull_request (x2)", trig == 2, f"count={trig}")
check("tier extract step present", "Extract T1/T2 tier scope" in ci)
for p in ["src/frontend/*", "src/core/*", "src/runtime/*", "src/stdlib/*",
          "src/tooling/*", "src/ai/*", "src/cuda/*", "include/*"]:
    check(f"extract path {p}", p in ci)
check("T3 dirs NOT in extract",
      "src/web/*" not in ci and "src/polyglot/*" not in ci
      and "src/enterprise/*" not in ci)
check("gate step present", "Tier-scoped summary and gate" in ci)
check("COVERAGE_FLOOR env present", "COVERAGE_FLOOR" in ci)
check("tier codecov flags", "flags: t1-core,t2-ai" in ci)
check("original codecov step intact", "Upload to codecov.io" in ci)
check("original coverage.info filters intact", "'*/_deps/*'" in ci)

print("== 5. CHANGELOG.md")
ch = load("CHANGELOG.md")
p44 = ch.find("P4-4: Release engineering & stability channels (Task 39)")
check("P4-4 entry present", p44 > 0)
check("no duplicate P4-4 entry", ch.count("P4-4: Release engineering") == 1)
unrel = ch.find("[Unreleased]")
add = ch.find("### Added", unrel)
check("P4-4 inside [Unreleased] Added", unrel >= 0 and add >= 0 and add < p44)
fld = ch.find("- **`fuzz/leak_driver`", add)
check("P4-4 precedes fuzz/leak_driver bullet", 0 < p44 < fld)

print("== 6. GRAND_PLAN.md")
gp = load("GRAND_PLAN.md")
check("P4-4 heading once", gp.count("### 7.4 P4-4") == 1)
check("Task 39 LANDED note", "Update (2026-10-27, Task 39): LANDED" in gp)
acc = gp.find("two consecutive minor releases ship from the new pipeline")
note = gp.find("Update (2026-10-27, Task 39): LANDED")
check("LANDED note follows acceptance line", 0 < acc < note)

print("== 7. docs/showcase.md")
sc = load("docs/showcase.md")
check("links docs/versioning.md", "[docs/versioning.md](versioning.md)" in sc)
check("trigger truth stated", "that trigger now actually exists" in sc)

print("== 7b. cliff.toml (v2 rewrite)")
cl = load("cliff.toml")
check("array-of-tables parsers", "[[git.commit_parsers]]" in cl)
check("no bare inline-table parsers",
      "\n{ message" not in cl and cl.count("\n{ ") == 0)
check("no invalid changelog.changes sections",
      re.search(r"^\[changelog\.changes\]", cl, re.M) is None)
check("feat->MINOR policy flag", "features_always_bump_minor = true" in cl)
check("breaking->MAJOR flag", "breaking_always_bump_major = true" in cl)
check("protect_breaking_commits", "protect_breaking_commits = true" in cl)
check("correct GitHub owner/repo",
      'owner = "RudyCity"' in cl and 'repo = "rudy-lang"' in cl)
check("body template present", 'body = """' in cl)
check("chore grouped (Changed)", "^(refactor|docs|test|build|ci|chore)" in cl)

print("== 8. YAML parse (optional)")
try:
    import yaml  # noqa: F401
    for path in [".github/workflows/ci.yml", ".github/workflows/version-bump.yml",
                 ".github/workflows/release.yml"]:
        try:
            data = yaml.safe_load(load(path))
            check(f"yaml parse {path}", isinstance(data, dict) and "jobs" in data)
        except Exception as e:  # noqa: BLE001
            check(f"yaml parse {path}", False, repr(e))
except ImportError:
    print("  [skip] PyYAML not importable on this interpreter")

print()
if FAILS:
    print(f"VERIFY_T39_FAILED ({len(FAILS)}): " + "; ".join(FAILS))
    sys.exit(1)
print(f"VERIFY_T39_OK ({len(OKS)} checks passed)")
