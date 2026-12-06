#!/usr/bin/env sh
# Run a Windows-only compiler through wibo. Use only for PE compilers; the
# native agbcc and the 32-bit Linux gcc2.96 do not need this.
#
#   with_wibo.sh WIBO CC1.EXE [args...]
set -e
if [ $# -lt 2 ]; then
  echo "usage: $0 WIBO CC1.EXE [args...]" >&2
  exit 2
fi
WIBO="$1"; shift
exec "$WIBO" "$@"
