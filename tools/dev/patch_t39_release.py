#!/usr/bin/env python3
"""patch_t39_release.py - P4-4 (Task 39) remote patcher.

Applies idempotent, content-anchored patches to:
  .github/workflows/ci.yml   (release/** trigger + tier-scoped coverage gate)
  CHANGELOG.md               ([Unreleased] Added entry)
  GRAND_PLAN.md              (P4-4 LANDED update note)
  docs/showcase.md           (versioning section: policy link + trigger truth)

CRLF-aware: each file's EOL style is detected and anchors/replacements are
rebuilt with it. Every patch asserts its anchor count before substituting;
already-applied patches are detected by their unique markers and skipped.
Exit code 0 = all patches applied (or already present), 1 = any failure.
"""
import io
import sys

FILES_DONE = []


def load(path):
    with io.open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def save(path, text):
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def eol_of(text):
    return "\r\n" if "\r\n" in text else "\n"


def sub_once(text, old, new, label, expect=1):
    n = text.count(old)
    if n != expect:
        raise SystemExit(f"FAIL {label}: anchor count {n} != expected {expect}")
    return text.replace(old, new, expect)


def patch_ci():
    path = ".github/workflows/ci.yml"
    text = load(path)
    eol = eol_of(text)
    nl = eol
    if nl == "\r\n":
        text = text.replace("\r\n", "\n")
    changed = False

    # ---- 1. trigger: add release/** to push + pull_request branches -----
    old_tr = "    branches: [master, main]"
    if "branches: [master, main, 'release/**']" not in text:
        n = text.count(old_tr)
        if n != 2:
            raise SystemExit(f"FAIL ci trigger: anchor count {n} != 2")
        text = text.replace(old_tr, "    branches: [master, main, 'release/**']")
        changed = True
        print("ci.yml: trigger -> [master, main, 'release/**'] (x2)")
    else:
        print("ci.yml: trigger already patched (skip)")

    # ---- 2. tier-scoped coverage steps before the fuzz job --------------
    anchor = (
        "          verbose: true\n"
        "          token: ${{ secrets.CODECOV_TOKEN }}\n"
        "\n"
        "  fuzz:"
    )
    marker = "Extract T1/T2 tier scope"
    if marker not in text:
        n = text.count(anchor)
        if n != 1:
            raise SystemExit(f"FAIL ci tier block: anchor count {n} != 1")
        block = nl.join([
            "          verbose: true",
            "          token: ${{ secrets.CODECOV_TOKEN }}",
            "",
            "      # -------------------------------------------------------------",
            "      # P4-4: tier-scoped coverage gate (docs/versioning.md section 6).",
            "      # Gate paths = T1 (frontend/core/runtime/stdlib/tooling) + T2",
            "      # (ai/cuda). T3 (web/polyglot/enterprise) never gates a release.",
            "      # -------------------------------------------------------------",
            "      - name: Extract T1/T2 tier scope",
            "        run: |",
            "          lcov --extract coverage.info \\",
            "               'src/frontend/*' 'src/core/*' 'src/runtime/*' 'src/stdlib/*' \\",
            "               'src/tooling/*' 'src/ai/*' 'src/cuda/*' 'include/*' \\",
            "               --output-file coverage-t12.info \\",
            "               --rc lcov_branch_coverage=1 \\",
            "               --ignore-errors unused,empty || \\",
            "          lcov --extract coverage.info \\",
            "               'src/frontend/*' 'src/core/*' 'src/runtime/*' 'src/stdlib/*' \\",
            "               'src/tooling/*' 'src/ai/*' 'src/cuda/*' 'include/*' \\",
            "               --output-file coverage-t12.info \\",
            "               --rc lcov_branch_coverage=1",
            "",
            "      - name: Tier-scoped summary and gate",
            "        env:",
            "          # Advisory until the first baseline run; then set to the",
            "          # observed baseline (ratchet only moves up) to make the gate",
            "          # blocking. Policy: docs/versioning.md section 6.",
            "          COVERAGE_FLOOR: \"\"",
            "        run: |",
            "          SUMMARY=$(lcov --summary coverage-t12.info --ignore-errors unused 2>&1 || lcov --summary coverage-t12.info 2>&1)",
            "          echo \"$SUMMARY\"",
            "          LINE=$(echo \"$SUMMARY\" | grep -oP 'lines\\.+: *[0-9.]+ % \\( *[0-9]+ of [0-9]+ lines\\)' | grep -oP '[0-9.]+ %(?= \\()' | head -1)",
            "          if [ -z \"$LINE\" ]; then",
            "            LINE=$(echo \"$SUMMARY\" | grep -oP 'lines\\.+\\s*\\K[0-9.]+(?=\\s*%)' | head -1)",
            "          fi",
            "          if [ -z \"$LINE\" ]; then",
            "            echo 'GATE=advisory (could not parse line coverage; check lcov output format)'",
            "            exit 0",
            "          fi",
            "          echo \"T1/T2 line coverage: ${LINE}%\"",
            "          if [ -z \"$COVERAGE_FLOOR\" ]; then",
            "            echo \"GATE=advisory (COVERAGE_FLOOR unset; ratchet per docs/versioning.md)\"",
            "            exit 0",
            "          fi",
            "          OK=$(awk -v v=\"$LINE\" -v f=\"$COVERAGE_FLOOR\" 'BEGIN{print (v+0>=f+0) ? 1 : 0}')",
            "          if [ \"$OK\" != \"1\" ]; then",
            "            echo \"GATE=FAIL: T1/T2 line coverage ${LINE}% < floor ${COVERAGE_FLOOR}%\"",
            "            exit 1",
            "          fi",
            "          echo \"GATE=PASS (${LINE}% >= ${COVERAGE_FLOOR}%)\"",
            "",
            "      - name: Upload tier-scoped lcov as artifact",
            "        uses: actions/upload-artifact@v4",
            "        with:",
            "          name: coverage-t12-lcov",
            "          path: coverage-t12.info",
            "          retention-days: 14",
            "",
            "      - name: Upload tier-scoped coverage to codecov.io",
            "        if: always()",
            "        uses: codecov/codecov-action@v4",
            "        with:",
            "          files: coverage-t12.info",
            "          flags: t1-core,t2-ai",
            "          fail_ci_if_error: false",
            "          token: ${{ secrets.CODECOV_TOKEN }}",
            "",
            "  fuzz:",
        ])
        text = text.replace(anchor, block, 1)
        changed = True
        print("ci.yml: tier-scoped coverage steps inserted before fuzz job")
    else:
        print("ci.yml: tier block already present (skip)")

    if changed:
        if nl == "\r\n":
            text = text.replace("\n", "\r\n")
        save(path, text)
        FILES_DONE.append(path)
    print("ci.yml OK")


def patch_changelog():
    path = "CHANGELOG.md"
    text = load(path)
    eol = eol_of(text)
    if eol == "\r\n":
        text = text.replace("\r\n", "\n")
    marker = "P4-4: Release engineering & stability channels (Task 39)"
    if marker in text:
        print("CHANGELOG.md: entry already present (skip)")
        return
    anchor = "### Added\n\n- **`fuzz/leak_driver`"
    n = text.count(anchor)
    if n < 1:
        raise SystemExit(f"FAIL CHANGELOG: unreleased-Added anchor missing ({n})")
    entry = (
        "### Added\n\n"
        "- **P4-4: Release engineering & stability channels (Task 39)**: "
        "`docs/versioning.md` (new) publishes the version policy - semver with a "
        "tier-scoped compatibility contract (T1/T2 breaking changes require an RFC "
        "and a MAJOR bump; T3 never gates a release), the conventional-commit "
        "to semver mapping computed by git-cliff, the zero-manual-edit changelog "
        "pipeline, and the `release/7.x` stable-branch practice (`fix:`-only "
        "backports, PATCH tags cut from the stable tip, `release/**` CI gate). "
        "`version-bump.yml` gains the long-documented `push: master` trigger (the "
        "docs promised it, the trigger did not exist) plus a concurrency group; "
        "`release.yml` resolves the tag up front and generates the GitHub Release "
        "notes with the same pinned git-cliff (v2.13.1) as the bump workflow, so "
        "the release body, the CHANGELOG section, and the version choice all come "
        "from one source of truth; `ci.yml` runs the fast-build gate on "
        "`release/**` and the coverage job extracts a T1/T2-only report "
        "(`coverage-t12.info`, flags `t1-core`/`t2-ai`) with an advisory-first "
        "ratchet gate (`COVERAGE_FLOOR`, docs/versioning.md section 6). "
        "Hand-editing `CHANGELOG.md` is reserved for the frozen historical "
        "sections from here on.\n- **`fuzz/leak_driver`"
    )
    text = sub_once(text, anchor, entry, "CHANGELOG Added", 1)
    if eol == "\r\n":
        text = text.replace("\n", "\r\n")
    save(path, text)
    FILES_DONE.append(path)
    print("CHANGELOG.md OK")


def patch_grand_plan():
    path = "GRAND_PLAN.md"
    text = load(path)
    eol = eol_of(text)
    if eol == "\r\n":
        text = text.replace("\r\n", "\n")
    marker = "Update (2026-10-27, Task 39): LANDED"
    if marker in text:
        print("GRAND_PLAN.md: update note already present (skip)")
        return
    anchor = ("- **Acceptance:** two consecutive minor releases ship from the new "
              "pipeline with zero manual changelog editing.")
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"FAIL GRAND_PLAN: acceptance anchor count {n} != 1")
    note = (
        anchor + "\n\n"
        "- **Update (2026-10-27, Task 39): LANDED.** `docs/versioning.md` "
        "publishes the policy: semver with a tier-scoped compatibility contract, "
        "the conventional-commit to semver mapping, the zero-manual-edit "
        "changelog pipeline, and the `release/7.x` stable-branch practice. "
        "`version-bump.yml` gained the `push: master` trigger its docs always "
        "claimed plus a concurrency group; `release.yml` resolves the tag up "
        "front and generates release notes with the same pinned git-cliff "
        "(v2.13.1) as the bump workflow; `ci.yml` now gates `release/**` and "
        "the coverage job reports a T1/T2-only scope "
        "(`src/{frontend,core,runtime,stdlib,tooling,ai,cuda}` + `include/`, "
        "T3 dirs excluded) with an advisory-first `COVERAGE_FLOOR` ratchet. "
        "The acceptance (two consecutive minor releases through the pipeline "
        "with zero manual changelog editing) is a process metric: the pipeline "
        "is in place from this task forward."
    )
    text = text.replace(anchor, note, 1)
    if eol == "\r\n":
        text = text.replace("\n", "\r\n")
    save(path, text)
    FILES_DONE.append(path)
    print("GRAND_PLAN.md OK")


def patch_showcase():
    path = "docs/showcase.md"
    text = load(path)
    eol = eol_of(text)
    if eol == "\r\n":
        text = text.replace("\r\n", "\n")
    marker = "docs/versioning.md"
    if "policy lives in\n[docs/versioning.md](versioning.md)" in text or \
       "[docs/versioning.md](versioning.md)" in text:
        print("showcase.md: already patched (skip)")
        return
    anchor = "on every push to `master`. See"
    n = text.count(anchor)
    if n != 1:
        raise SystemExit(f"FAIL showcase: anchor count {n} != 1")
    repl = (
        "on every push to `master` (P4-4: that trigger now actually exists), "
        "generate the GitHub Release notes at tag time with the same pinned "
        "git-cliff, and document the `release/7.x` stable-branch practice; "
        "the full policy - semver with a tier-scoped compatibility contract, "
        "the zero-manual changelog pipeline, and the stable-branch rules - "
        "lives in [docs/versioning.md](versioning.md). See"
    )
    text = text.replace(anchor, repl, 1)
    if eol == "\r\n":
        text = text.replace("\n", "\r\n")
    save(path, text)
    FILES_DONE.append(path)
    print("showcase.md OK")


def main():
    patch_ci()
    patch_changelog()
    patch_grand_plan()
    patch_showcase()
    print("\nAll patches applied:", ", ".join(FILES_DONE) or "(none new)")
    print("PATCH_T39_OK")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        print(e)
        sys.exit(1)
