#!/usr/bin/env sh
set -eu

DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$DIR"

BIN=""
if [ -x "./bin/sba_tui" ]; then
    BIN="./bin/sba_tui"
elif [ -x "./target/release/sba_tui" ]; then
    BIN="./target/release/sba_tui"
fi

if [ -z "$BIN" ]; then
    echo "[SBA] Native TUI binary not found (bin/sba_tui)." >&2
    echo "[SBA] Download a prebuilt release, or build from source with:" >&2
    echo "      cargo build --release -p sba-tui" >&2
    exit 1
fi

exec "$BIN" "$@"
