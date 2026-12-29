#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if (( $# > 1 )) || [[ $# == 1 && $1 != --framework && $1 != --sft ]]; then
    echo "Usage: scripts/check.sh [--framework|--sft]" >&2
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
lake env lean -DwarningAsError=true tests/SFT.lean
lake env leanchecker Packing.Layout Packing.Attention Packing.Loss Packing.Check Packing.Equivalence \
    Packing.Wire Packing.SFT.Source Packing.SFT.Labels Packing.SFT.Equivalence Packing.SFT.Objective \
    Packing.SFT.Compatibility Packing.SFT.Positions Packing.SFT.Json Packing.SFT.Window Packing.SFT.Distributed Packing.SFT \
    Packing Main
"$python" tests/check.py
"$python" tests/sft.py

.lake/build/bin/packing --emit-lean examples/transformers.json > "$tmp/Replay.lean"
lake env lean -DwarningAsError=true "$tmp/Replay.lean"
sed 's/causal := true/causal := false/' "$tmp/Replay.lean" > "$tmp/Tampered.lean"
if lake env lean "$tmp/Tampered.lean" > "$tmp/diagnostic" 2>&1; then
    echo "unexpected acceptance of tampered replay" >&2
    exit 1
fi
grep -q 'Tactic .*decide' "$tmp/diagnostic"
echo "Kernel replay passed and the altered trace was rejected"

if [[ ${1:-} == --framework || ${1:-} == --sft ]]; then
    "$python" scripts/capture.py --sweep --out "$tmp/observed.json"
    cmp "$tmp/observed.json" examples/transformers.json
    echo "The captured collator, support and targets match the committed trace"
fi

lake env lean -DwarningAsError=true tests/WindowAudit.lean
lake env leanchecker Packing.Accumulation Packing.Measured Window
"$python" tests/window.py
"$python" tests/measured.py
if [[ ${1:-} == --framework || ${1:-} == --sft ]]; then
    mkdir "$tmp/ddp"
    "$python" scripts/capture_ddp.py --out "$tmp/ddp"
    for name in ddp empty tail local-mean; do
        cmp "$tmp/ddp/$name.json" "examples/$name.json"
    done
    for name in ddp empty tail local-mean bad-backward; do
        cmp "$tmp/ddp/measured/$name.json" "examples/measured/$name.json"
    done
fi

.lake/build/bin/packing --emit-sft-lean examples/sft/trl.json > "$tmp/SFTReplay.lean"
lake env lean -DwarningAsError=true "$tmp/SFTReplay.lean"
.lake/build/bin/window --emit-lean --sft examples/sft/llama-batch.json \
    examples/sft/llama-window.json > "$tmp/JoinedReplay.lean"
lake env lean -DwarningAsError=true "$tmp/JoinedReplay.lean"
sed 's/numItems := 9/numItems := 10/' "$tmp/JoinedReplay.lean" > "$tmp/WrongCount.lean"
if lake env lean "$tmp/WrongCount.lean" > "$tmp/diagnostic" 2>&1; then
    echo "unexpected acceptance of changed SFT denominator" >&2
    exit 1
fi
grep -q 'Tactic .*decide' "$tmp/diagnostic"
echo "SFT and joined DDP kernel replays passed, including a negative denominator test"

if [[ ${1:-} == --sft ]]; then
    "$python" scripts/capture_sft.py --out "$tmp/trl.json"
    cmp "$tmp/trl.json" examples/sft/trl.json
    "$python" tests/framework_sft.py
    "$python" tests/ddp_sft.py
fi

lake env leanchecker Packing.KV
"$python" tests/kv_replay.py
if [[ ${1:-} == --framework || ${1:-} == --sft ]]; then
    "$python" scripts/capture_kv.py --out "$tmp/kv"
    for name in swap compact stale hole positions equal skipped wrong; do
        cmp "$tmp/kv/$name.json" "examples/kv/$name.json"
    done
    "$python" tests/framework_kv.py
fi
