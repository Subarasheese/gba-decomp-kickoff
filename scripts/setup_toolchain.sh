#!/usr/bin/env bash
# Fetch the GBA matching-decomp toolchain without root.
#
#   setup_toolchain.sh [DEST]        DEST defaults to ./toolchain
#
# Installs:
#   agbcc                 GCC 2.9-arm-000512 (pret/agbcc)   native Linux x86-64
#   agbcc-fe8j, agbccpp   optional variants                  native Linux x86-64
#   gcc2.96               Camelot GCC 2.96 (32-bit i386)      needs 32-bit glibc
#   arm-none-eabi-*       modern GNU binutils (extracted from the Arch package)
#   wibo                  only relevant for Windows-only compilers
#
# Nothing here needs sudo. Every download is public and pinned upstream.
set -euo pipefail

DEST="${1:-./toolchain}"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
echo "toolchain -> $DEST"

fetch() { # url out
  local url="$1" out="$2"
  if [ -s "$out" ]; then echo "have $(basename "$out")"; return; fi
  echo "fetch $(basename "$out")"
  curl -fL --retry 3 -o "$out.part" "$url"
  mv "$out.part" "$out"
}

# --- binutils: extract the Arch package (no root) --------------------------
if [ ! -x "$DEST/binutils/usr/bin/arm-none-eabi-as" ]; then
  fetch "https://geo.mirror.pkgbuild.com/extra/os/x86_64/arm-none-eabi-binutils-2.47-1-x86_64.pkg.tar.zst" \
        "$DEST/binutils.pkg.tar.zst"
  mkdir -p "$DEST/binutils"
  tar --zstd -xf "$DEST/binutils.pkg.tar.zst" -C "$DEST/binutils"
fi
BIN="$DEST/binutils/usr/bin"
"$BIN/arm-none-eabi-as" --version | head -1

# --- agbcc ----------------------------------------------------------------
if [ ! -x "$DEST/agbcc/bin/agbcc" ]; then
  fetch "https://github.com/pret/agbcc/releases/download/release/agbcc.tar.gz" "$DEST/agbcc.tar.gz"
  mkdir -p "$DEST/agbcc"
  tar xzf "$DEST/agbcc.tar.gz" -C "$DEST/agbcc"
fi
chmod +x "$DEST"/agbcc/bin/* 2>/dev/null || true
test -x "$DEST/agbcc/bin/agbcc" && echo "agbcc: ok"

# --- optional compiler variants (best effort) -----------------------------
if [ "${MINIMAL:-0}" != 1 ]; then
if [ ! -x "$DEST/agbcc-fe8j/bin/agbcc" ]; then
  if fetch "https://github.com/laqieer/agbcc/releases/download/fe8j-v1/agbcc.tar.gz" "$DEST/agbcc-fe8j.tar.gz"; then
    mkdir -p "$DEST/agbcc-fe8j"
    tar xzf "$DEST/agbcc-fe8j.tar.gz" -C "$DEST/agbcc-fe8j"
    chmod +x "$DEST"/agbcc-fe8j/bin/* 2>/dev/null || true
  fi
fi
if [ ! -x "$DEST/agbccpp/bin/agbcc" ]; then
  if fetch "https://github.com/notyourav/agbcc/releases/download/cp/agbcc.tar.gz" "$DEST/agbccpp.tar.gz"; then
    mkdir -p "$DEST/agbccpp"
    tar xzf "$DEST/agbccpp.tar.gz" -C "$DEST/agbccpp"
    chmod +x "$DEST"/agbccpp/bin/* 2>/dev/null || true
  fi
fi
if [ ! -d "$DEST/gcc2.96/usr/local/bin" ]; then
  if fetch "https://github.com/SBird1337/camelot-gcc/releases/download/2.96/gcc-2.96-20000731-armelf.tar.gz" "$DEST/gcc2.96.tar.gz"; then
    mkdir -p "$DEST/gcc2.96"
    tar xzf "$DEST/gcc2.96.tar.gz" -C "$DEST/gcc2.96"
  fi
fi

fi  # MINIMAL

# --- optional: wibo (only for Windows-only compilers) ---------------------
if [ "${MINIMAL:-0}" != 1 ] && [ ! -x "$DEST/wibo" ]; then
  if fetch "https://github.com/decompals/wibo/releases/download/1.2.0/wibo-x86_64" "$DEST/wibo"; then
    chmod +x "$DEST/wibo" 2>/dev/null || true
  fi
fi

# --- optional: Python venv for the survey and the lifter -------------------
# Capstone decodes for the survey, Unicorn runs the equivalence checks, and
# Z3 extends the input search and proves untested branch outcomes unreachable.
# pycparser lets the permuter (scripts/matcher) parse and rewrite C.
if [ "${MINIMAL:-0}" != 1 ]; then
  [ -x "$DEST/venv/bin/python" ] || python3 -m venv "$DEST/venv" 2>/dev/null || true
  [ -x "$DEST/venv/bin/pip" ] && "$DEST/venv/bin/pip" -q install \
    'capstone>=5,<6' 'unicorn>=2.1,<2.2' z3-solver pycparser 2>/dev/null || true
fi

cat > "$DEST/env.sh" <<EOF
export GBA_TC="$DEST"
export GBA_AS="$BIN/arm-none-eabi-as"
export GBA_LD="$BIN/arm-none-eabi-ld"
export GBA_OBJCOPY="$BIN/arm-none-eabi-objcopy"
export GBA_OBJDUMP="$BIN/arm-none-eabi-objdump"
export GBA_NM="$BIN/arm-none-eabi-nm"
export GBA_AR="$BIN/arm-none-eabi-ar"
export AGBCC="$DEST/agbcc/bin/agbcc"
export WIBO="$DEST/wibo"
EOF
echo
echo "done. source $DEST/env.sh"
