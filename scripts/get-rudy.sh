#!/usr/bin/env bash
#
# get-rudy.sh — 1-Liner Quick Installer for RudyLang (Prebuilt Binary)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.sh | bash
#   # or for system-wide install:
#   curl -fsSL https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.sh | sudo bash
#
# Environment Variables:
#   RUDY_VERSION     Tag to install (e.g. "v7.254.0"), default: latest release
#   RUDY_INSTALL_DIR Custom install directory (default: /usr/local/bin or ~/.local/bin)
#

set -euo pipefail

REPO="RudyCity/rudy-lang"

# 1. Colors & Output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m'

info() {
    printf "${BLUE}${BOLD}==>${NC} %s\n" "$*"
}

success() {
    printf "${GREEN}${BOLD}✓${NC} %s\n" "$*"
}

error() {
    printf "${RED}${BOLD}ERROR:${NC} %s\n" "$*" >&2
}

# 2. OS & Architecture Detection
OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
case "$OS" in
    linux*)
        PLATFORM="linux"
        ;;
    darwin*)
        PLATFORM="macos"
        ;;
    msys*|mingw*|cygwin*)
        error "Windows detected. Please use PowerShell installer:"
        echo "  irm https://raw.githubusercontent.com/RudyCity/rudy-lang/master/scripts/get-rudy.ps1 | iex"
        exit 1
        ;;
    *)
        error "Unsupported operating system: $OS"
        exit 1
        ;;
esac

ARCH="$(uname -m)"
case "$ARCH" in
    x86_64|amd64)
        ARCH_NAME="x86_64"
        ;;
    arm64|aarch64)
        ARCH_NAME="arm64"
        ;;
    *)
        error "Unsupported architecture: $ARCH"
        exit 1
        ;;
esac

ASSET_NAME="rudy-${PLATFORM}-${ARCH_NAME}.tar.gz"

# 3. Determine Installation Target
if [ -n "${RUDY_INSTALL_DIR:-}" ]; then
    TARGET_DIR="$RUDY_INSTALL_DIR"
elif [ "$(id -u)" -eq 0 ]; then
    TARGET_DIR="/usr/local/bin"
elif [ -w "/usr/local/bin" ]; then
    TARGET_DIR="/usr/local/bin"
else
    TARGET_DIR="$HOME/.local/bin"
fi

mkdir -p "$TARGET_DIR"

# 4. Check Download Tools (curl / wget)
DOWNLOADER=""
if command -v curl >/dev/null 2>&1; then
    DOWNLOADER="curl"
elif command -v wget >/dev/null 2>&1; then
    DOWNLOADER="wget"
else
    error "Neither 'curl' nor 'wget' was found. Please install either tool to continue."
    exit 1
fi

# 5. Determine Version & Download URL
VERSION="${RUDY_VERSION:-latest}"

info "Detecting RudyLang release ($VERSION)..."

if [ "$VERSION" = "latest" ]; then
    DOWNLOAD_URL="https://github.com/${REPO}/releases/latest/download/${ASSET_NAME}"
else
    # Ensure 'v' prefix
    case "$VERSION" in
        v*) TAG="$VERSION" ;;
        *)  TAG="v$VERSION" ;;
    esac
    DOWNLOAD_URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET_NAME}"
fi

# 6. Download & Extract
TMP_DIR="$(mktemp -d -t rudy-install-XXXXXX)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

TMP_ARCHIVE="$TMP_DIR/$ASSET_NAME"

info "Downloading ${ASSET_NAME}..."
if [ "$DOWNLOADER" = "curl" ]; then
    if ! curl -fSL --progress-bar "$DOWNLOAD_URL" -o "$TMP_ARCHIVE"; then
        error "Failed to download $DOWNLOAD_URL."
        echo "Please check available releases at: https://github.com/${REPO}/releases" >&2
        exit 1
    fi
else
    if ! wget -q --show-progress "$DOWNLOAD_URL" -O "$TMP_ARCHIVE"; then
        error "Failed to download $DOWNLOAD_URL."
        echo "Please check available releases at: https://github.com/${REPO}/releases" >&2
        exit 1
    fi
fi

info "Extracting to ${TARGET_DIR}..."
tar -xzf "$TMP_ARCHIVE" -C "$TMP_DIR"

if [ ! -f "$TMP_DIR/rudy" ]; then
    error "Archive did not contain executable binary 'rudy'."
    exit 1
fi

install -m 0755 "$TMP_DIR/rudy" "$TARGET_DIR/rudy"

# 7. Verification & PATH notice
RUDY_EXEC="$TARGET_DIR/rudy"
if [ -x "$RUDY_EXEC" ]; then
    INSTALLED_VER="$("$RUDY_EXEC" --version 2>/dev/null || echo "RudyLang")"
    success "Successfully installed ${INSTALLED_VER}!"
    echo "       Location: $RUDY_EXEC"
else
    error "Installation verification failed for $RUDY_EXEC."
    exit 1
fi

# Check if target is in PATH
PATH_FOUND=false
IFS=':' read -ra ADDR <<< "$PATH"
for p in "${ADDR[@]}"; do
    if [ "$p" = "$TARGET_DIR" ]; then
        PATH_FOUND=true
        break
    fi
done

if [ "$PATH_FOUND" = false ]; then
    echo ""
    printf "${BLUE}${BOLD}NOTE:${NC} %s is not currently in your PATH.\n" "$TARGET_DIR"
    echo "To access 'rudy' from any terminal, add this to your shell profile (~/.bashrc, ~/.zshrc):"
    echo ""
    echo "    export PATH=\"$TARGET_DIR:\$PATH\""
    echo ""
    echo "Then reload your shell: source ~/.bashrc"
else
    echo ""
    echo "Run 'rudy --help' or 'rudy' to start exploring!"
fi
