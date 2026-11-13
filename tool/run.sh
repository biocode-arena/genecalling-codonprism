#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <genome.fna> <out.gff3> [threads]" >&2
    exit 1
fi

GENOME="$1"
OUT_GFF="$2"
THREADS="${3:-8}"

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/bin/codonprism"

if [ ! -x "$BIN" ]; then
    "$DIR/build.sh"
fi

export OMP_NUM_THREADS="$THREADS"
exec "$BIN" "$GENOME" "$OUT_GFF" "$THREADS"
