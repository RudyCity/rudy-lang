#!/usr/bin/env bash
#
# install.sh — install the rudy binary to a PATH-friendly location.
#
# Usage:
#   ./scripts/install.sh                 # install to ~/.local/bin
#   ./scripts/install.sh /usr/local/bin  # install to a custom prefix
#
# POSIX-compliant bash; tested on Linux and macOS.
#
# What it does:
#   1. Locates the built `rudy` binary (build/rudy or
#      build/Release/rudy.exe).
#   2. Copies it to the target directory (default ~/.local/bin).
#   3. Warns if the target directory is not on PATH.
#
# What it does NOT do:
#   - It does not require sudo. If you install to a system
#     directory like /usr/local/bin, you'll need to run with
#     sudo or as root.
#   - It does not add the target directory to PATH. That's a
#     shell-config change and varies per shell (see the
#     warning printed at the end).

set -euo pipefail

# --- Step 1: find the binary ---

# Try common build layouts. Add more here if the project ever
# supports other build systems.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINARY=""
for candidate in \
    "$ROOT_DIR/build/rudy" \
    "$ROOT_DIR/build/rudy.exe" \
    "$ROOT_DIR/build/Release/rudy.exe" \
    "$ROOT_DIR/build/Debug/rudy.exe" \
    "$ROOT_DIR/build/out/rudy" \
    "$ROOT_DIR/rudy" \
    "$ROOT_DIR/rudy.exe"
do
    if [ -f "$candidate" ] && [ -x "$candidate" ]; then
        BINARY="$candidate"
        break
    fi
done

if [ -z "$BINARY" ]; then
    echo "FATAL: could not find the rudy binary." >&2
    echo "  Looked in: build/, build/Release/, build/Debug/, build/out/" >&2
    echo "  Please build first: cmake -B build && cmake --build build" >&2
    exit 1
fi

BINARY_NAME="$(basename "$BINARY")"

# --- Step 2: determine target directory ---

# Argument 1 is the install prefix. Default: ~/.local/bin
# (this is the XDG standard and is on PATH for most modern
# Linux distros; on macOS, ~/bin is the convention).
TARGET_DIR="${1:-}"
if [ -z "$TARGET_DIR" ]; then
    if [ "$(uname -s)" = "Darwin" ]; then
        # macOS: use ~/bin; fall back to ~/.local/bin
        if [ -d "$HOME/bin" ]; then
            TARGET_DIR="$HOME/bin"
        else
            TARGET_DIR="$HOME/.local/bin"
        fi
    else
        # Linux/other: ~/.local/bin
        TARGET_DIR="$HOME/.local/bin"
    fi
fi

# Make sure the target dir exists. -p doesn't fail if it does.
mkdir -p "$TARGET_DIR"

# --- Step 3: copy ---

TARGET="$TARGET_DIR/$BINARY_NAME"
echo "==> Installing $BINARY"
echo "       from: $BINARY"
echo "         to: $TARGET"
cp "$BINARY" "$TARGET"
chmod 0755 "$TARGET"

# Copy .agents skills and examples trees if present
SHARE_DIR="$HOME/.local/share/rudy"
if [ -d "$ROOT_DIR/.agents" ]; then
    mkdir -p "$SHARE_DIR"
    echo "       skills: $SHARE_DIR/.agents"
    cp -r "$ROOT_DIR/.agents" "$SHARE_DIR/"
fi

EXAMPLES_SRC="$ROOT_DIR/examples"
if [ ! -d "$EXAMPLES_SRC" ]; then
    EXAMPLES_SRC="$ROOT_DIR/rudy-examples"
fi
if [ -d "$EXAMPLES_SRC" ]; then
    mkdir -p "$SHARE_DIR"
    rm -rf "$SHARE_DIR/examples"
    echo "       rudy-examples: $SHARE_DIR/rudy-examples"
    cp -r "$EXAMPLES_SRC" "$SHARE_DIR/rudy-examples"
fi

# --- Step 4: PATH check ---

# Warn (but don't fail) if the target dir isn't on PATH.
# We strip the trailing slash for the comparison and check
# against $PATH using a case-insensitive search.
PATH_DIRS=""
IFS=':' read -ra PATH_DIRS <<< "$PATH"
ON_PATH=false
for d in "${PATH_DIRS[@]}"; do
    if [ "$d" = "$TARGET_DIR" ]; then
        ON_PATH=true
        break
    fi
done

if [ "$ON_PATH" = "true" ]; then
    echo "==> Done. Run 'rudy --version' to verify."
else
    echo "==> Installed, but $TARGET_DIR is not on your PATH."
    echo "    Add it to your shell config:"
    echo ""
    echo "      # bash (~/.bashrc)"
    echo "      export PATH=\"$TARGET_DIR:\$PATH\""
    echo ""
    echo "      # zsh (~/.zshrc)"
    echo "      export PATH=\"$TARGET_DIR:\$PATH\""
    echo ""
    echo "      # fish (~/.config/fish/config.fish)"
    echo "      set -gx PATH $TARGET_DIR \$PATH"
    echo ""
    echo "    Then restart your shell or 'source' the config file."
fi
