#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# CPU component benchmark only. No live endpoint or remote cluster dependency.
if [[ -x "$HOME/th/run-slot.sh" && ${TH_SLOT_HELD:-0} != 1 ]]; then
    exec "$HOME/th/run-slot.sh" bash ./autoresearch.sh
fi
exec cargo run --quiet --offline --locked --release --manifest-path rust/Cargo.toml -p cuteafd-core --example decode_policy_replay
