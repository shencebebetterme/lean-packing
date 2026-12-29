#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ $# == 1 && $1 != --framework ]]; then
    echo "Usage: scripts/check.sh [--framework]" >&2
    exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONOPTIMIZE=0
python="${PYTHON:-python3}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

lake --wfail build
lake env lean -DwarningAsError=true tests/Audit.lean
lake env lean -DwarningAsError=true tests/Counterexamples.lean
lake env leanchecker Packing.Layout Packing.Attention Packing.Loss Packing.Check Packing.Equivalence Packing Main
"$python" tests/check.py

.lake/build/bin/packing --emit-lean examples/transformers.json > "$tmp/Replay.lean"
lake env lean -DwarningAsError=true "$tmp/Replay.lean"
sed 's/causal := true/causal := false/' "$tmp/Replay.lean" > "$tmp/Tampered.lean"
if lake env lean "$tmp/Tampered.lean" > "$tmp/diagnostic" 2>&1; then
    echo "unexpected acceptance of tampered replay" >&2
    exit 1
fi
grep -q 'Tactic .*decide' "$tmp/diagnostic"
echo "Kernel replay passed and the altered trace was rejected"

if [[ ${1:-} == --framework ]]; then
    "$python" scripts/capture.py --sweep --out "$tmp/observed.json"
    cmp "$tmp/observed.json" examples/transformers.json
    echo "The captured collator, support and targets match the committed trace"
fi

lake env lean -DwarningAsError=true tests/WindowAudit.lean
lake env leanchecker Packing.Accumulation Window
"$python" tests/window.py
if [[ ${1:-} == --framework ]]; then
    mkdir "$tmp/ddp"
    "$python" scripts/capture_ddp.py --out "$tmp/ddp"
    for name in ddp empty tail local-mean; do
        cmp "$tmp/ddp/$name.json" "examples/$name.json"
    done
fi
