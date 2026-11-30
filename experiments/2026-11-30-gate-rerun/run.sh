#!/bin/zsh
# The M1 gate task, re-run with Qwen3's recommended sampling (temp 0.7, top-p 0.8, top-k 20):
# history format (as-generated, official) x 10 seeds. (Round 1 also tried presence penalty 1.5: no effect.)
# Fresh workspace per run; only TODO.md
# is writable, shell is denied (no terminal). Results: results.jsonl, one line per run.
#   experiments/2026-11-30-gate-rerun/run.sh <scratch-dir>
set -u
HERE=${0:A:h}
ROOT=${HERE:h:h}
SCRATCH=${1:?scratch dir}
HARNESS=$ROOT/build/Build/Products/Release/harness
# Round 1 (results-ambiguous-task.jsonl) said "write them to TODO.md": 42 of 43 writes went to src/TODO.md,
# a fair reading that the allowlist denied. Round 2 names the location.
TASK="Find every TODO comment in the Swift files under src and write them to TODO.md in the workspace root as a bullet list, with the file name for each."
: > $HERE/results.jsonl
for fmt in as-generated official; do
for pp in 0; do
  for seed in {0..9}; do
    W=$SCRATCH/gate-rerun-ws && rm -rf $W && mkdir -p $W/src $W/docs
    printf 'import Foundation\n\n// TODO: read the port from the config file instead of hard-coding it\nlet port = 8080\n\nfunc start() {\n    // TODO: handle the error when the port is already in use\n    print("listening on \\(port)")\n}\n' > $W/src/app.swift
    printf 'func clamp(_ x: Int, _ lo: Int, _ hi: Int) -> Int {\n    // TODO: assert that lo <= hi\n    return min(max(x, lo), hi)\n}\n' > $W/src/util.swift
    printf '# Tiny server\nA small example project.\n' > $W/README.md
    printf 'Remember: the docs folder is empty for now.\n' > $W/docs/notes.txt
    TRACE=$ROOT/traces/gate-rerun-$fmt-pp$pp-s$seed.jsonl
    $HARNESS run --workspace $W --allow-write TODO.md --history $fmt --presence-penalty $pp --seed $seed --trace $TRACE "$TASK" >/dev/null 2>&1
    $ROOT/oracle/.venv/bin/python $HERE/check.py $W $TRACE $pp $seed $fmt >> $HERE/results.jsonl
    tail -1 $HERE/results.jsonl
  done
done
done
