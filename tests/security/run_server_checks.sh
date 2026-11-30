#!/usr/bin/env bash
#
# Server-hardening checks (regression gate for the web/serve fixes).
#
# Usage:
#   tests/security/run_server_checks.sh [path-to-rudy] [port]
#
# Drives a real HTTP server built from a fixture app and asserts:
#   * the app binds loopback only,
#   * bearer auth rejects missing/wrong tokens and never leaks the body,
#   * a credential-guarded app does not emit a wildcard CORS origin,
#   * a spoofed X-Forwarded-For does not authenticate,
#   * a client that resets the connection while the server is writing does not
#     kill the process (POSIX SIGPIPE regression) and the next request is served,
#   * `rudy serve --api-key ""` fails instead of silently disabling auth.
#
# Exit status: 0 when every check passes, 1 on any failure, 2 on setup errors.

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd) || exit 2
fixtures=${RUDY_SECURITY_FIXTURES:-"$repo_root/tests/fixtures/security"}

rudy=${1:-}
if [ -z "$rudy" ]; then
    rudy=${RUDY_BIN:-"$repo_root/build/rudy"}
fi
case $rudy in
    /*) : ;;
    *) rudy="$repo_root/$rudy" ;;
esac
if [ ! -x "$rudy" ]; then
    echo "SETUP: rudy binary not executable: $rudy" >&2
    exit 2
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "SETUP: python3 is required" >&2
    exit 2
fi

port=${2:-18099}
work=$(mktemp -d "${TMPDIR:-/tmp}/rudy-server.XXXXXX") || exit 2
passes=0
fails=0

cleanup() {
    for pid in ${srv_pid:-} ${serve_pid:-}; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            kill -9 "$pid" 2>/dev/null
        fi
    done
    rm -rf "$work"
}
trap cleanup EXIT INT TERM

ok()   { passes=$((passes + 1)); printf '  [PASS] %s\n' "$1"; }
bad()  { fails=$((fails + 1)); printf '  [FAIL] %s -- %s\n' "$1" "${2:-}"; }
check() { if [ "$2" = "$3" ]; then ok "$1"; else bad "$1" "expected '$3', got '$2'"; fi; }

log="$work/server.log"
SERVER_CHECK_PORT="$port" "$rudy" "$fixtures/web_server_probe.rdy" >"$log" 2>&1 &
srv_pid=$!

started=0
for _ in $(seq 1 60); do
    if grep -qi 'Listening on' "$log" 2>/dev/null; then started=1; break; fi
    if ! kill -0 "$srv_pid" 2>/dev/null; then break; fi
    sleep 0.25
done
if [ "$started" -ne 1 ]; then
    echo "SETUP: server did not start" >&2
    cat "$log" >&2
    exit 2
fi
sleep 0.5

echo "== bind address =="
if command -v ss >/dev/null 2>&1; then
    if ss -ltn 2>/dev/null | grep -q "127.0.0.1:$port"; then
        ok "app listens on 127.0.0.1:$port"
    else
        bad "app listens on 127.0.0.1:$port" "$(ss -ltn 2>/dev/null | grep ":$port" || echo 'no listener')"
    fi
    if ss -ltn 2>/dev/null | grep -qE "(0\.0\.0\.0|\*|\[::\]):$port"; then
        bad "app does not bind every interface" "wildcard listener present"
    else
        ok "app does not bind every interface"
    fi
else
    echo "  [SKIP] ss not available; bind check skipped"
fi

echo "== auth =="
out=$(python3 "$script_dir/server_probe_client.py" "$port" auth 2>&1) || true
printf '%s\n' "$out" | sed 's/^/    /'
val() { printf '%s\n' "$out" | sed -n "s/^$1=//p" | head -1; }
check "unauthenticated request is 401" "$(val status_unauth)" "401"
check "wrong token is 401" "$(val status_wrong)" "401"
check "valid token is 200" "$(val status_ok)" "200"
check "valid token gets the body" "$(val body_ok)" "yes"
check "unauthenticated request leaks nothing" "$(val leak_unauth)" "no"

echo "== cors =="
out=$(python3 "$script_dir/server_probe_client.py" "$port" cors 2>&1) || true
printf '%s\n' "$out" | sed 's/^/    /'
acao=$(val acao)
case $acao in
    absent) ok "guarded app emits no Access-Control-Allow-Origin" ;;
    *'*'*) bad "guarded app emits no wildcard CORS origin" "$acao" ;;
    *) ok "guarded app emits an explicit origin ($acao)" ;;
esac

echo "== forwarded-header spoof =="
out=$(python3 "$script_dir/server_probe_client.py" "$port" xff 2>&1) || true
printf '%s\n' "$out" | sed 's/^/    /'
check "spoofed X-Forwarded-For does not authenticate" "$(val status_xff_spoof)" "401"

echo "== client reset (SIGPIPE) =="
python3 "$script_dir/server_probe_client.py" "$port" reset >/dev/null 2>&1 || true
sleep 0.5
if kill -0 "$srv_pid" 2>/dev/null; then
    ok "server survives client resets"
else
    bad "server survives client resets" "process died"
fi
out=$(python3 "$script_dir/server_probe_client.py" "$port" followup 2>&1) || true
printf '%s\n' "$out" | sed 's/^/    /'
check "next request is still served" "$(val status_followup)" "200"
bytes=$(val body_bytes)
if [ -n "$bytes" ] && [ "$bytes" -gt 200000 ]; then ok "next response carries the body"; else bad "next response carries the body" "bytes=$bytes"; fi

kill -9 "$srv_pid" 2>/dev/null || true
wait "$srv_pid" 2>/dev/null || true
srv_pid=""

echo "== serve --api-key guard =="
keylog="$work/serve-key.log"
( cd "$work" && env -u SERVER_CHECK_PORT "$rudy" serve missing-on-purpose.rmdl --api-key "" >"$keylog" 2>&1 )
rc=$?
if [ "$rc" -ne 0 ]; then ok "empty --api-key exits non-zero"; else bad "empty --api-key exits non-zero" "rc=$rc"; fi
if grep -qi 'api-key' "$keylog"; then ok "empty --api-key is explained"; else bad "empty --api-key is explained" "$(head -3 "$keylog" | tr '\n' ' ')"; fi

echo "== serve worker pool (slowloris / concurrency) =="
serve_port=$((port + 1))
serve_log="$work/serve.log"
"$rudy" serve "$fixtures/valid_tiny.gguf" --host 127.0.0.1 --port "$serve_port" --threads 1 >"$serve_log" 2>&1 &
serve_pid=$!
serve_up=0
for _ in $(seq 1 80); do
    if grep -qi 'Listening On' "$serve_log" 2>/dev/null; then serve_up=1; break; fi
    if ! kill -0 "$serve_pid" 2>/dev/null; then break; fi
    sleep 0.25
done
if [ "$serve_up" -ne 1 ]; then
    bad "serve starts for the worker-pool check" "$(head -3 "$serve_log" | tr '\n' ' ')"
else
    ok "serve starts for the worker-pool check"
    sleep 0.3
    out=$(python3 "$script_dir/server_probe_client.py" "$serve_port" starve 2>&1) || true
    printf '%s\n' "$out" | sed 's/^/    /'
    check "a slowloris does not stall another client" "$(val slowloris_status)" "200"
    secs=$(val slowloris_seconds)
    if [ -n "$secs" ] && awk "BEGIN{exit !($secs <= 2.0)}"; then
        ok "starved request served within 2 s ($secs s)"
    else
        bad "starved request served within 2 s" "took ${secs:-?} s"
    fi
    check "two concurrent requests both complete" "$(val concurrent_statuses)" "200,200"
    check "server survives a reset mid-response" "$(val after_reset_status)" "200"

    echo "== serve SIGINT shutdown =="
    kill -INT "$serve_pid" 2>/dev/null
    shut=0
    for _ in $(seq 1 40); do
        if ! kill -0 "$serve_pid" 2>/dev/null; then shut=1; break; fi
        sleep 0.25
    done
    if [ "$shut" -eq 1 ]; then
        wait "$serve_pid" 2>/dev/null
        ok "SIGINT terminates the serve process"
        if python3 - "$serve_port" <<'PYCHK'
import socket
import sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(0)
sys.exit(1)
PYCHK
        then
            ok "listening socket is gone after SIGINT"
        else
            bad "listening socket is gone after SIGINT" "port still accepting connections"
        fi
    else
        bad "SIGINT terminates the serve process" "still running after 10 s"
    fi
    serve_pid=""
fi

printf '\n== %d check(s) passed, %d failed ==\n' "$passes" "$fails"
if [ "$fails" -ne 0 ]; then
    printf 'RESULT: FAIL\n' >&2
    exit 1
fi
printf 'RESULT: PASS\n'
exit 0
