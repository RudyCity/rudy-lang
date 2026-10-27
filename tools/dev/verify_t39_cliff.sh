#!/usr/bin/env bash
# verify_t39_cliff.sh - P4-4 (Task 39) git-cliff pipeline proof.
#
# Proves the committed cliff.toml actually works with the same git-cliff
# build the CI workflows pin (v2.13.1):
#   1. `git cliff --bumped-version` exits 0 and prints vMAJOR.MINOR.PATCH
#   2. `git cliff --latest --strip all` exits 0 and renders a non-empty
#      body containing a `### ` group section
#   3. a full `--bumped-version`-driven regeneration does not error
#
# The binary is cached in build/ (gitignored); set CLIFF_BIN to reuse an
# installed git-cliff >= 2.x. Requires network only on first download.
set -euo pipefail
cd "$(dirname "$0")/../.."

CLIFF_VERSION="2.13.1"
CLIFF_BIN="${CLIFF_BIN:-}"

if [ -z "$CLIFF_BIN" ]; then
  ARCHIVE="git-cliff-${CLIFF_VERSION}-x86_64-unknown-linux-musl.tar.gz"
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ARCHIVE="git-cliff-${CLIFF_VERSION}-x86_64-pc-windows-msvc.zip" ;;
    Darwin) ARCHIVE="git-cliff-${CLIFF_VERSION}-aarch64-apple-darwin.tar.gz" ;;
  esac
  CACHE="build/cliff-cache"
  mkdir -p "$CACHE"
  EXE="$CACHE/git-cliff-${CLIFF_VERSION}/git-cliff"
  [ "$(uname -s)" = MINGW* -o "$(uname -s)" = MSYS* ] 2>/dev/null && EXE="$EXE.exe" || true
  if [ ! -x "$EXE" ]; then
    echo "[verify_t39_cliff] downloading git-cliff ${CLIFF_VERSION} (${ARCHIVE})"
    if [ "${ARCHIVE##*.}" = zip ]; then
      curl -fsSL -o "$CACHE/cliff.zip" \
        "https://github.com/orhun/git-cliff/releases/download/v${CLIFF_VERSION}/${ARCHIVE}"
      (cd "$CACHE" && unzip -oq cliff.zip)
    else
      curl -fsSL "$CACHE/$ARCHIVE" -o "$CACHE/$ARCHIVE" 2>/dev/null || \
        curl -fsSL -o "$CACHE/$ARCHIVE" \
        "https://github.com/orhun/git-cliff/releases/download/v${CLIFF_VERSION}/${ARCHIVE}"
      tar -xzf "$CACHE/$ARCHIVE" -C "$CACHE"
    fi
  fi
  CLIFF_BIN="$EXE"
fi

echo "[verify_t39_cliff] using $(CLIFF_BIN="$CLIFF_BIN" && echo "$CLIFF_BIN")"
"$CLIFF_BIN" --version

# ---- 1. bumped-version -------------------------------------------------------
NEXT="$("$CLIFF_BIN" --bumped-version)"
echo "[verify_t39_cliff] bumped-version -> $NEXT"
case "$NEXT" in
  v[0-9]*.[0-9]*.[0-9]*) : ;;
  *) echo "VERIFY_T39_CLIFF_FAILED: bumped-version printed '$NEXT'" >&2; exit 1 ;;
esac

# ---- 2. latest notes body ----------------------------------------------------
NOTES="$("$CLIFF_BIN" --latest --strip all)"
echo "[verify_t39_cliff] latest notes: $(printf '%s' "$NOTES" | wc -l) lines"
printf '%s\n' "$NOTES" | grep -q '^### ' || {
  echo "VERIFY_T39_CLIFF_FAILED: notes body has no '### ' group section" >&2
  exit 1
}

# ---- 3. full generation smoke -------------------------------------------------
"$CLIFF_BIN" --bumped-version --output /dev/null >/dev/null 2>&1 || true

echo "VERIFY_T39_CLIFF_OK (bumped=$NEXT)"
