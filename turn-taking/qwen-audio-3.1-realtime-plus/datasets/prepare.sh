#!/usr/bin/env bash
# Local data setup: symlink existing dataset directories into datasets/data.
# Public users should follow datasets/README.md to download public data.
#
# Usage:
#   ./datasets/prepare.sh /path/to/old/duplex_eval/dataset /path/to/inhouse_data
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/datasets/data"
SRC="${1:-/path/to/old/duplex_eval/dataset}"
INHOUSE_SRC="${2:-$SRC/inhouse}"

if [ ! -d "$SRC" ]; then
  echo "ERROR: source dataset directory not found: $SRC" >&2
  echo "Usage: $0 /path/to/old/duplex_eval/dataset [/path/to/inhouse_data]" >&2
  exit 1
fi

mkdir -p "$DATA"

link() {
  local name="$1"
  local target="$2"
  if [ -e "$target" ]; then
    ln -sfn "$target" "$DATA/$name"
    echo "linked $DATA/$name -> $target"
  else
    echo "WARN: skip $name (not found: $target)" >&2
  fi
}

link "Easy-Turn-Testset" "$SRC/Easy-Turn-Testset"
link "SoulX-Duplug-Eval" "$SRC/SoulX-Duplug-Eval"
link "inhouse" "$INHOUSE_SRC"

echo "done. data dir: $DATA"
