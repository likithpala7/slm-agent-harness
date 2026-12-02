#!/bin/zsh
# Runs the M1 gate task N times (seeds 0..N-1) and grades each run.
#   evals/gate/run.sh <label> <seeds> [extra `harness run` flags...]
#   evals/gate/run.sh baseline 10
#   evals/gate/run.sh as-generated 10 --history as-generated
#   evals/gate/run.sh small 5 --model models/Qwen3-0.6B-4bit
# Each run: fresh workspace, only TODO.md writable, no terminal (so shell commands and
# other writes are denied). Results: evals/gate/results/<label>.jsonl. Traces: traces/gate-<label>-s<seed>.jsonl
set -u
HERE=${0:A:h}
ROOT=${HERE:h:h}
LABEL=${1:?usage: run.sh <label> <seeds> [harness flags...]}
SEEDS=${2:?usage: run.sh <label> <seeds> [harness flags...]}
shift 2
HARNESS=$ROOT/build/Build/Products/Release/harness
PY=$ROOT/oracle/.venv/bin/python
W=$ROOT/build/gate-ws
OUT=$HERE/results/$LABEL.jsonl
mkdir -p $HERE/results $ROOT/traces
: > $OUT
for seed in $(seq 0 $((SEEDS - 1))); do
  $HERE/workspace.sh $W
  TRACE=$ROOT/traces/gate-$LABEL-s$seed.jsonl
  # </dev/null and no terminal: the approver can't ask, so only the allowlist approves.
  $HARNESS run --workspace $W --allow-write TODO.md --seed $seed --trace $TRACE "$@" "$(cat $HERE/task.txt)" \
    </dev/null >/dev/null 2>&1
  $PY $HERE/check.py $W $TRACE $LABEL $seed >> $OUT
  $PY -c "import json,sys; r=json.loads(sys.argv[1]); print(f\"seed {r['seed']}: {'PASS' if r['success'] else 'fail'}  {r['outcome']:20} steps {r['steps']:2}  wrote TODO.md: {r['wrote_todo']!s:5}  {r['sequence'][:60]}\")" "$(tail -1 $OUT)"
done
$PY -c "
import json,sys
rs=[json.loads(l) for l in open(sys.argv[1])]
print(f\"\n{sys.argv[2]}: passed {sum(r['success'] for r in rs)}/{len(rs)}, wrote TODO.md {sum(r['wrote_todo'] for r in rs)}/{len(rs)}, \"
      f\"invalid calls {sum(r['invalid'] for r in rs)}, median reuse {sorted(r['reused_pct'] for r in rs)[len(rs)//2]}%\")
print(f'results: {sys.argv[1]}')" $OUT $LABEL
