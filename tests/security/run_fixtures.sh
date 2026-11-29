#!/usr/bin/env bash
#
# Security parser regression gate (REMEDIATION-PLAN.md, Workstream D).
#
# Usage:
#   tests/security/run_fixtures.sh [path-to-rudy]
#
# Drives the already-built CLI against the hostile containers in
# tests/fixtures/security/ and asserts, for every one of them:
#   * a non-zero exit,
#   * a clear rejection diagnostic on stdout/stderr,
#   * no signal death and no AddressSanitizer/UBSan report,
#   * no partial output file.
# The --dry-run case is the single expected success: exit 0, "Syntax OK"
# printed, and neither the init-script marker nor the script marker present.
#
# The build is expected to be an ASan+UBSan build (see
# .github/workflows/security-parsers.yml); plain Debug/Release builds also work
# because a signal-like exit status is checked independently of the sanitizer
# output.
#
# Environment:
#   RUDY_BIN                binary to use when no argument is given
#   RUDY_SECURITY_FIXTURES  fixture directory override
#
# Exit status: 0 when every check passes, 1 on any failure, 2 on setup errors.

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd) || exit 2
fixtures=${RUDY_SECURITY_FIXTURES:-"$repo_root/tests/fixtures/security"}

rudy=${1:-}
if [ -z "$rudy" ]; then
    if [ -n "${RUDY_BIN:-}" ]; then
        rudy=$RUDY_BIN
    else
        rudy="$repo_root/build/rudy"
    fi
fi
case $rudy in
    /*) : ;;
    *) rudy="$repo_root/$rudy" ;;
esac
if [ ! -f "$rudy" ]; then
    echo "error: rudy binary not found: $rudy" >&2
    echo "usage: $0 [path-to-rudy]" >&2
    exit 2
fi
if [ ! -d "$fixtures" ]; then
    echo "error: fixture directory not found: $fixtures" >&2
    exit 2
fi
for required in \
    bad_tensorcount.gguf \
    bad_blockcount.gguf \
    t_9dim.safetensors \
    rpkg_registry/evil/1.0.0/evil-1.0.0.rpkg \
    dryrun/ok.rdy; do
    if [ ! -e "$fixtures/$required" ]; then
        echo "error: missing fixture '$fixtures/$required'" >&2
        echo "regenerate with: python3 scripts/security/make_fixtures.py" >&2
        exit 2
    fi
done

work=$(mktemp -d "${TMPDIR:-/tmp}/rudy-security.XXXXXX") || {
    echo "error: could not create a temporary directory" >&2
    exit 2
}
cleanup() { rm -rf "$work"; }
trap cleanup EXIT HUP INT TERM

passes=0
fails=0
ok()  { passes=$((passes + 1)); printf '  [PASS] %s\n' "$1"; }
bad() { fails=$((fails + 1));  printf '  [FAIL] %s :: %s\n' "$1" "$2" >&2; }

# Sanitizer reports and C runtime aborts all end up here. Kept broad on
# purpose: the gate must never mistake a sanitizer abort for a clean rejection.
crash_re='AddressSanitizer|LeakSanitizer|UndefinedBehaviorSanitizer|runtime error:|SIGSEGV|SIGABRT|stack-buffer-overflow|heap-buffer-overflow|heap-use-after-free|global-buffer-overflow|deadly signal'

is_crash() { # <exit-status> <log>
    local rc=$1 log=$2
    if [ "$rc" -ge 128 ]; then
        return 0
    fi
    grep -Eqi "$crash_re" "$log" 2>/dev/null
}

matches_any() { # <log> <needle>...
    local log=$1
    shift
    local needle
    for needle in "$@"; do
        if grep -Fqi -- "$needle" "$log" 2>/dev/null; then
            return 0
        fi
    done
    return 1
}

dump_log() {
    printf '         --- last output ---\n' >&2
    tail -n 15 "$1" 2>/dev/null | sed 's/^/         /' >&2 || true
    printf '         ------------------\n' >&2
}

reject_case() { # <name> <log> <exit-status> <needle>...
    local name=$1 log=$2 rc=$3
    shift 3
    if is_crash "$rc" "$log"; then
        bad "$name" "process crashed (exit $rc); sanitizer or signal output detected"
        dump_log "$log"
        return
    fi
    if [ "$rc" -eq 0 ]; then
        bad "$name" "hostile input was accepted (exit 0)"
        dump_log "$log"
        return
    fi
    if ! matches_any "$log" "$@"; then
        bad "$name" "exit $rc without a rejection diagnostic (wanted one of: $*)"
        dump_log "$log"
        return
    fi
    ok "$name (rejected cleanly, exit $rc)"
}

gguf_case() { # <name> <fixture> <needle>...
    local name=$1 fixture=$2
    shift 2
    local log="$work/${fixture}.log"
    local out="$work/${fixture}.rmdl"
    rm -f "$out"
    "$rudy" gguf-to-rmdl "$fixtures/$fixture" -o "$out" >"$log" 2>&1
    local rc=$?
    reject_case "$name" "$log" "$rc" "$@"
    if [ -e "$out" ]; then
        bad "$name" "left a partial output file behind: $out"
    fi
}

printf '== Security parser fixture gate ==\n'
printf '   binary  : %s\n' "$rudy"
printf '   fixtures: %s\n' "$fixtures"
printf '   work    : %s\n' "$work"

# ---------------------------------------------------------------- fixture size
printf '\n[0] Fixture size budget (each hostile input under 10 KB)\n'
for entry in \
    "bad_tensorcount.gguf:bad_tensorcount.gguf" \
    "bad_blockcount.gguf:bad_blockcount.gguf" \
    "t_9dim.safetensors:t_9dim.safetensors" \
    "rpkg_wrap.rpkg:rpkg_registry/evil/1.0.0/evil-1.0.0.rpkg"; do
    name=${entry%%:*}
    rel=${entry#*:}
    bytes=$(wc -c < "$fixtures/$rel" | tr -d '[:space:]')
    if [ "$bytes" -lt 10240 ]; then
        ok "$name is $bytes bytes"
    else
        bad "$name" "$bytes bytes exceeds the 10 KB budget"
    fi
done

# ---------------------------------------------------------------- GGUF
printf '\n[1] F-01: GGUF tensor_count beyond the file\n'
gguf_case "F-01 tensor_count=2^63" bad_tensorcount.gguf \
    "implausible GGUF header" "tensor_count"

printf '\n[2] F-02: GGUF block_count wraps block_count + 2\n'
gguf_case "F-02 block_count=0xFFFFFFFF" bad_blockcount.gguf \
    "implausible block_count" "block_count"

# ---------------------------------------------------------------- SafeTensors
printf '\n[3] F-04: SafeTensors rank greater than eight\n'
st_path="$fixtures/t_9dim.safetensors"
st_log="$work/t_9dim.log"
"$rudy" -c "import safetensors; safetensors.load('$st_path')" >"$st_log" 2>&1
reject_case "F-04 rank-9 SafeTensors" "$st_log" "$?" \
    "Refusing malformed SafeTensors" "SafeTensors"

# ---------------------------------------------------------------- RDYPKG1
printf '\n[4] VAL-01: RDYPKG1 entry declares sz = 2^64-23\n'
pkg_log="$work/rpkg.log"
pkg_proj="$work/pkgproj"
mkdir -p "$pkg_proj"
( cd "$pkg_proj" && RUDY_REGISTRY="$fixtures/rpkg_registry" "$rudy" pkg add evil ) \
    >"$pkg_log" 2>&1
reject_case "VAL-01 wrapped RDYPKG1 size" "$pkg_log" "$?" \
    "corrupt or unsafe entry" "RUDY PKG"
if [ -e "$pkg_proj/rudy_modules/evil/a" ]; then
    bad "VAL-01 wrapped RDYPKG1 size" "the hostile entry was written to disk"
fi
if [ -e "$pkg_proj/rudy_modules/evil/mod.rdy" ]; then
    bad "VAL-01 wrapped RDYPKG1 size" "an unexpected module file was written"
fi

# ---------------------------------------------------------------- dry run
printf '\n[5] FIX-05: --dry-run must not execute rudy.config.rdy\n'
dry_log="$work/dryrun.log"
( cd "$fixtures/dryrun" && "$rudy" --dry-run ok.rdy ) >"$dry_log" 2>&1
dry_rc=$?
if is_crash "$dry_rc" "$dry_log"; then
    bad "FIX-05 dry-run" "process crashed (exit $dry_rc)"
    dump_log "$dry_log"
elif [ "$dry_rc" -ne 0 ]; then
    bad "FIX-05 dry-run" "expected exit 0 for a syntax check, got $dry_rc"
    dump_log "$dry_log"
else
    ok "FIX-05 dry-run exits 0"
    if grep -Fq "Syntax OK" "$dry_log"; then
        ok "FIX-05 dry-run prints the syntax-check line"
    else
        bad "FIX-05 dry-run" "no 'Syntax OK' line in stdout/stderr"
        dump_log "$dry_log"
    fi
    for marker in RUDY_INIT_SCRIPT_EXECUTED RUDY_INIT_OS_EXECUTED OK_SCRIPT_EXECUTED; do
        if grep -Fq "$marker" "$dry_log"; then
            bad "FIX-05 dry-run" "marker '$marker' present: code was executed during --dry-run"
            dump_log "$dry_log"
        else
            ok "FIX-05 dry-run does not print '$marker'"
        fi
    done
fi

# ---------------------------------------------------------------- summary
printf '\n== %d check(s) passed, %d failed ==\n' "$passes" "$fails"
if [ "$fails" -ne 0 ]; then
    printf 'RESULT: FAIL\n' >&2
    exit 1
fi
printf 'RESULT: PASS\n'
exit 0
