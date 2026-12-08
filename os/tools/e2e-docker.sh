#!/usr/bin/env bash
# os/tools/e2e-docker.sh -- build the RudyOS container image and prove that it
# really boots and serves the kernel HTTP dashboard through the published port.
#
# This is the container-level counterpart of os/tools/e2e-linux.sh: the image
# itself is the artifact under test (build stage compiles the disk image, runtime
# stage boots it with QEMU). It also waits for the Docker HEALTHCHECK to go
# healthy, which validates the image end to end.
#
# Usage:
#   bash os/tools/e2e-docker.sh [--no-build] [--tag NAME] [--port N] [--timeout S]
#                                [--hardened]
#
# Exit codes: 0 = all checks passed, 1 = a check failed, 2 = precondition failed.
set -euo pipefail

OS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$OS_DIR/build"
EVIDENCE_DIR="$BUILD_DIR/evidence"
DOCKER_LOG="$BUILD_DIR/docker-serial.log"

TAG="${IMAGE_TAG:-rudyos:e2e}"
NAME="${CONTAINER_NAME:-rudyos-e2e}"
PORT=8090
TIMEOUT=240
HARDENED=0
DO_BUILD=1

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-build) DO_BUILD=0 ;;
        --tag) TAG="$2"; shift ;;
        --port) PORT="$2"; shift ;;
        --timeout) TIMEOUT="$2"; shift ;;
        --hardened) HARDENED=1 ;;
        -h|--help)
            sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "e2e-docker: unknown argument: $1" >&2
            exit 2
            ;;
    esac
    shift
done

pass=0
fail=0
skip=0

check() {
    local status="$1" name="$2" detail="${3:-}"
    case "$status" in
        PASS) pass=$((pass + 1)) ;;
        SKIP) skip=$((skip + 1)) ;;
        FAIL) fail=$((fail + 1)) ;;
        *) echo "e2e-docker: bad status $status" >&2; exit 2 ;;
    esac
    if [ -n "$detail" ]; then
        printf '[%s] %s -- %s\n' "$status" "$name" "$detail"
    else
        printf '[%s] %s\n' "$status" "$name"
    fi
}

cleanup() {
    docker rm -f "$NAME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# ------------------------------------------------------------------ preconditions
if ! command -v docker >/dev/null 2>&1; then
    echo 'e2e-docker: docker CLI not found' >&2
    exit 2
fi
if ! docker info >/dev/null 2>&1; then
    echo 'e2e-docker: the Docker daemon is not reachable (start Docker Desktop / dockerd)' >&2
    exit 2
fi
if ! command -v curl >/dev/null 2>&1; then
    echo 'e2e-docker: curl is required for the HTTP checks' >&2
    exit 2
fi

mkdir -p "$EVIDENCE_DIR"
cleanup

# ------------------------------------------------------------------------- build
if [ "$DO_BUILD" -eq 1 ]; then
    epoch="${SOURCE_DATE_EPOCH:-$(git -C "$(cd "$OS_DIR/.." && pwd)" log -1 --format=%ct 2>/dev/null || echo 0)}"
    echo "== docker build -t $TAG (SOURCE_DATE_EPOCH=$epoch)"
    docker build -f "$OS_DIR/docker/Dockerfile" -t "$TAG" \
        --build-arg "SOURCE_DATE_EPOCH=$epoch" "$OS_DIR"
else
    echo "== docker build skipped (--no-build), image: $TAG"
    if ! docker image inspect "$TAG" >/dev/null 2>&1; then
        echo "e2e-docker: image $TAG not found; run without --no-build first" >&2
        exit 2
    fi
fi

# --------------------------------------------------------------------------- run
echo '== docker run'
run_args=(-d --name "$NAME" -p "127.0.0.1:${PORT}:8090")
if [ "$HARDENED" -eq 1 ]; then
    # The image already runs as uid 1001; make the root filesystem read-only and
    # give QEMU's screendump the only writable path it needs.
    run_args+=(--read-only --tmpfs /tmp:rw,size=64m)
fi
if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
    run_args+=(--device=/dev/kvm)
    check PASS 'host: /dev/kvm is exposed to the container'
else
    check SKIP 'host: /dev/kvm is exposed to the container' 'boot will use TCG'
fi

if ! docker run "${run_args[@]}" "$TAG" >/dev/null; then
    check FAIL 'docker run' 'container failed to start'
    echo 'RESULT: FAIL'
    exit 1
fi
check PASS 'docker run: container started (QEMU boots /rudyos.img)'
if [ "$HARDENED" -eq 1 ]; then
    check PASS 'hardened: read-only rootfs + 64m tmpfs'
    uid="$(docker exec "$NAME" id -u 2>/dev/null | tr -d '\r')" || uid=""
    if [ "$uid" = '1001' ]; then
        check PASS 'hardened: runs as unprivileged uid 1001'
    else
        check FAIL 'hardened: runs as unprivileged uid 1001' "uid=${uid:-unknown}"
    fi
else
    check SKIP 'hardened: read-only rootfs + 64m tmpfs' 'pass --hardened to enable'
fi

# ------------------------------------------------------------------------- HTTP
http_fetch() {
    local url="$1" out="$2" hdr="$3"
    local deadline=$((SECONDS + TIMEOUT))
    while [ "$SECONDS" -lt "$deadline" ]; do
        if curl -sS --max-time 5 -D "$hdr" -o "$out" "$url" 2>/dev/null \
            && grep -Eq '^HTTP/1\.[01] 200' "$hdr"; then
            return 0
        fi
        sleep 2
    done
    return 1
}

if http_fetch "http://127.0.0.1:${PORT}/" "$EVIDENCE_DIR/dashboard.html" "$EVIDENCE_DIR/http-headers.txt"; then
    check PASS 'GET / -> HTTP 200 through the published port'
    if grep -Eqi '^Content-Length:[[:space:]]*[0-9]+' "$EVIDENCE_DIR/http-headers.txt"; then
        check PASS 'GET / -> Content-Length header'
    else
        check FAIL 'GET / -> Content-Length header' 'missing from http-headers.txt'
    fi
    if grep -q 'RudyOS Dashboard' "$EVIDENCE_DIR/dashboard.html"; then
        check PASS 'GET / -> dashboard body'
    else
        check FAIL 'GET / -> dashboard body' 'dashboard.html empty or unexpected'
    fi
else
    check FAIL 'GET / -> HTTP 200 through the published port' \
        "no response within ${TIMEOUT}s on port ${PORT}"
    check FAIL 'GET / -> Content-Length header' 'no response'
    check FAIL 'GET / -> dashboard body' 'no response'
fi

if http_fetch "http://127.0.0.1:${PORT}/api/status" "$EVIDENCE_DIR/api-status.json" "$EVIDENCE_DIR/api-headers.txt"; then
    if grep -q '"ok":true' "$EVIDENCE_DIR/api-status.json"; then
        check PASS 'GET /api/status -> JSON ok:true'
    else
        check FAIL 'GET /api/status -> JSON ok:true' \
            "$(head -c 200 "$EVIDENCE_DIR/api-status.json" 2>/dev/null)"
    fi
else
    check FAIL 'GET /api/status -> JSON ok:true' 'no response'
fi

if docker logs "$NAME" >"$DOCKER_LOG" 2>&1; then
    check PASS 'docker logs captured'
else
    check FAIL 'docker logs captured' 'docker logs failed'
fi

# ------------------------------------------------------------- serial markers
serial_has() { grep -aqF -- "$1" "$DOCKER_LOG" 2>/dev/null; }

markers=(
    'RudyOS 0.5.17 (from-scratch x86_64 kernel)'
    'ring 3 + int 0x80'
    'network     : 10.0.2.15'
    'desktop     : framebuffer UI online'
    'demo        : /apps/hello exit=0'
    'demo        : /apps/capp exit=0'
)
for m in "${markers[@]}"; do
    if serial_has "$m"; then
        check PASS "serial marker: $m"
    else
        check FAIL "serial marker: $m" 'not in docker logs'
    fi
done

# A kernel-only build (--build-arg FETCH_BUSYBOX=0) legitimately lacks the
# /bin/busybox demo; only assert it when the image reported loading it.
if serial_has 'apps        : /bin/busybox'; then
    busybox_markers=(
        'Linux rudyos 0.5.17 RudyOS 0.5.17 x86_64 Linux'
        'demo        : busybox uname exit=0'
        'Hello from Alpine busybox on RudyOS!'
        'demo        : busybox echo exit=0'
    )
    for m in "${busybox_markers[@]}"; do
        if serial_has "$m"; then
            check PASS "busybox marker: $m"
        else
            check FAIL "busybox marker: $m" 'not in docker logs'
        fi
    done
else
    check SKIP 'busybox demo (/bin/busybox from raw disk)' \
        'image built without the pinned busybox'
fi

# ---------------------------------------------------------------- build manifest
# The runtime image ships /rudyos.checksums.txt (written by the build stage);
# verify the image that actually booted matches the manifest it carries.
if docker cp "$NAME:/rudyos.checksums.txt" "$EVIDENCE_DIR/checksums.txt" >/dev/null 2>&1 \
    && [ -s "$EVIDENCE_DIR/checksums.txt" ]; then
    check PASS 'manifest: /rudyos.checksums.txt copied'
    manifest_sha="$(awk '$2 == "rudyos.img" { print $1 }' "$EVIDENCE_DIR/checksums.txt")"
    live_sha="$(docker exec "$NAME" sha256sum /rudyos.img 2>/dev/null | cut -d' ' -f1)"
    if [ -n "$manifest_sha" ] && [ "$manifest_sha" = "$live_sha" ]; then
        check PASS "manifest: image sha256 matches ($live_sha)"
    else
        check FAIL 'manifest: image sha256 matches' \
            "manifest=${manifest_sha:-missing} live=${live_sha:-missing}"
    fi
else
    check FAIL 'manifest: /rudyos.checksums.txt copied' 'missing from image'
fi

# ------------------------------------------------------------------ screenshot
# QEMU serves its HMP monitor on container loopback (RUDYOS_MONITOR_PORT, 5599).
# Ask for a screendump, pull the PPM out, then convert it with the same tool the
# Windows harness uses (os/tools/screenshot.py) so both paths leave PNG evidence.
monitor_port="${RUDYOS_MONITOR_PORT:-5599}"
docker exec "$NAME" sh -c \
    "printf 'screendump /tmp/desktop.ppm\n' | nc -w 2 127.0.0.1 ${monitor_port}" \
    >/dev/null 2>&1 || true

# QEMU writes the ~6 MB PPM asynchronously; wait until its size stops growing.
prev=""
i=0
while [ "$i" -lt 30 ]; do
    size="$(docker exec "$NAME" stat -c %s /tmp/desktop.ppm 2>/dev/null || echo 0)"
    size="${size:-0}"
    if [ "$size" -gt 1000 ] && [ "$size" = "$prev" ]; then
        break
    fi
    prev="$size"
    i=$((i + 1))
    sleep 0.5
done

# `docker cp` cannot see tmpfs mounts, so stream the PPM through exec instead
# (works for both the default container and the --read-only + tmpfs variant).
if docker exec "$NAME" cat /tmp/desktop.ppm > "$EVIDENCE_DIR/desktop.ppm" 2>/dev/null \
    && [ -s "$EVIDENCE_DIR/desktop.ppm" ]; then
    check PASS 'screenshot: HMP screendump captured (desktop.ppm)'
    if command -v python3 >/dev/null 2>&1; then
        if python3 "$OS_DIR/tools/screenshot.py" --ppm-to-png \
                "$EVIDENCE_DIR/desktop.ppm" "$EVIDENCE_DIR/desktop.png" >/dev/null 2>&1 \
            && [ -s "$EVIDENCE_DIR/desktop.png" ]; then
            check PASS 'screenshot: desktop.png written'
        else
            check FAIL 'screenshot: desktop.png written' 'ppm-to-png conversion failed'
        fi
    else
        check SKIP 'screenshot: desktop.png written' 'python3 not available'
    fi
else
    check FAIL 'screenshot: HMP screendump captured (desktop.ppm)' 'docker cp failed'
    check SKIP 'screenshot: desktop.png written' 'no PPM to convert'
fi

# ------------------------------------------------------------------- healthcheck
health_deadline=$((SECONDS + 120))
health=unknown
while [ "$SECONDS" -lt "$health_deadline" ]; do
    health="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$NAME" 2>/dev/null || echo none)"
    if [ "$health" = 'healthy' ]; then
        break
    fi
    sleep 3
done
if [ "$health" = 'healthy' ]; then
    check PASS 'HEALTHCHECK: container reports healthy'
else
    check FAIL 'HEALTHCHECK: container reports healthy' "status=$health"
fi

# ----------------------------------------------------------------------- summary
echo
echo '================ RudyOS e2e (docker) summary ================'
printf 'PASS %d    SKIP %d    FAIL %d\n' "$pass" "$skip" "$fail"
if [ "$fail" -gt 0 ]; then
    echo 'RESULT: FAIL'
    exit 1
fi
echo 'RESULT: PASS'
exit 0
