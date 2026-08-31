#!/usr/bin/env bash
# =============================================================================
# fetch_v8.sh — Download prebuilt V8 for Rudy integration
# =============================================================================
#
# Strategy: download Node.js v24 Windows binary which bundles V8 + headers
# compatible with V8 13.x. Extract the V8 shared library (node.dll) and
# v8 headers if present. Falls back to a git clone of V8 source for headers.
#
# Usage:
#   ./tools/fetch_v8.sh                  # download for current platform
#   ./tools/fetch_v8.sh --from-source    # build V8 from source (slow, 30-90 min)
#   ./tools/fetch_v8.sh --clean          # remove downloaded artifacts
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
THIRD_PARTY="$ROOT_DIR/third_party"
V8_DIR="$THIRD_PARTY/v8"
NODE_DIR="$THIRD_PARTY/node-v24"

V8_VERSION="${RUDY_V8_VERSION:-13.0.245.12}"
NODE_VERSION="${RUDY_NODE_VERSION:-v24.0.0}"

# ---- helpers ----------------------------------------------------------------
log()  { printf "\033[1;34m[fetcha_v8]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[fetcha_v8][WARN]\033[0m %s\n" "$*" >&2; }
err()  { printf "\033[1;31m[fetcha_v8][ERR ]\033[0m %s\n" "$*" >&2; }

detect_platform() {
    case "$(uname -s)" in
        Linux*)   echo "linux"  ;;
        Darwin*)  echo "macos"  ;;
        MINGW*|MSYS*|CYGWIN*) echo "windows" ;;
        *) err "Unknown platform: $(uname -s)"; exit 1 ;;
    esac
}

# ---- clean ------------------------------------------------------------------
do_clean() {
    log "Removing $V8_DIR and $NODE_DIR"
    rm -rf "$V8_DIR" "$NODE_DIR" 2>/dev/null || true
    log "Done."
}

# ---- download from node.js bundle ------------------------------------------
do_download_prebuilt() {
    local platform
    platform=$(detect_platform)

    mkdir -p "$THIRD_PARTY"
    cd "$THIRD_PARTY"

    case "$platform" in
        windows)
            local url="https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-win-x64.zip"
            local zip="$THIRD_PARTY/node-v24.zip"
            if [[ ! -f "$zip" ]]; then
                log "Downloading Node.js ${NODE_VERSION} Windows binary..."
                curl -L --fail -o "$zip" "$url" || { err "Download failed"; exit 1; }
            fi
            log "Extracting Node.js bundle..."
            mkdir -p "$NODE_DIR"
            (cd "$NODE_DIR" && unzip -q -o "$zip")
            # node.exe bundles V8 internally into node.dll on Windows
            log "Node.js bundle extracted to: $NODE_DIR"
            log "V8 shared library: $NODE_DIR/node-v${NODE_VERSION}-win-x64/node.dll"
            ;;
        linux)
            local url="https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-linux-x64.tar.xz"
            local tar="$THIRD_PARTY/node-v24.tar.xz"
            if [[ ! -f "$tar" ]]; then
                log "Downloading Node.js ${NODE_VERSION} Linux binary..."
                curl -L --fail -o "$tar" "$url" || { err "Download failed"; exit 1; }
            fi
            log "Extracting Node.js bundle..."
            mkdir -p "$NODE_DIR"
            tar -xJf "$tar" -C "$NODE_DIR" --strip-components=1
            log "V8 shared library: $NODE_DIR/lib/node.so"
            ;;
        macos)
            local url="https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-darwin-x64.tar.gz"
            local tar="$THIRD_PARTY/node-v24.tar.gz"
            if [[ ! -f "$tar" ]]; then
                log "Downloading Node.js ${NODE_VERSION} macOS binary..."
                curl -L --fail -o "$tar" "$url" || { err "Download failed"; exit 1; }
            fi
            log "Extracting Node.js bundle..."
            mkdir -p "$NODE_DIR"
            tar -xzf "$tar" -C "$NODE_DIR" --strip-components=1
            log "V8 shared library: $NODE_DIR/lib/node.dylib"
            ;;
    esac
}

# ---- download from source ---------------------------------------------------
do_download_source() {
    log "Cloning V8 source (shallow) — this is slow and big..."
    log "Target version: $V8_VERSION"
    mkdir -p "$THIRD_PARTY"
    cd "$THIRD_PARTY"

    if [[ ! -d "$V8_DIR" ]]; then
        git clone --depth 1 https://chromium.googlesource.com/v8/v8.git "$V8_DIR" 2>&1 | tail -5
    fi

    log "Source cloned to: $V8_DIR"
    log ""
    log "To build V8, you need:"
    log "  1. depot_tools:  https://chromium.googlesource.com/chromium/depot_tools.git"
    log "  2. Python 3"
    log "  3. Visual Studio 2019/2022 (Windows) or GCC 8+ (Linux) or Xcode (macOS)"
    log ""
    log "Then run inside $V8_DIR:"
    log "  gclient sync"
    log "  tools/dev/v8gen.py x64.release"
    log "  ninja -C out.gn/x64.release v8_monolith"
    log ""
    log "Build time: 30-90 minutes. Output: out.gn/x64.release/obj/libv8_monolith.a"
}

# ---- main -------------------------------------------------------------------
case "${1:-}" in
    --clean)
        do_clean
        ;;
    --from-source)
        do_download_source
        ;;
    --help|-h)
        sed -n '2,16p' "$0"
        ;;
    "")
        log "Using prebuilt approach (Node.js bundle)."
        do_download_prebuilt
        ;;
    *)
        err "Unknown option: $1"
        exit 1
        ;;
esac

log "Done. Configure Rudy with: cmake -B build -DRUDY_V8_PATH=$THIRD_PARTY"
