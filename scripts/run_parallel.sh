#!/usr/bin/env bash
# Start several workers that share one experiment grid.
#
#   bash scripts/run_parallel.sh <main|ldp|dpsgd> <number of workers> [device]
#
# Examples:
#   bash scripts/run_parallel.sh dpsgd 12            # 12 CPU workers, one thread each
#   bash scripts/run_parallel.sh ldp 6 cuda:1        # 6 workers on GPU 1
#
# Workers run in the background (nohup) and keep running if the terminal is closed.
# Calling the script again adds workers; finished or claimed runs are never repeated.
# Threads per worker: THREADS=2 bash scripts/run_parallel.sh ...   (default 1)
set -e
cd "$(dirname "$0")/.."
STAGE=${1:?stage: main, ldp or dpsgd}; N=${2:?number of workers}; DEV=${3:-cpu}; THREADS=${THREADS:-1}
case "$STAGE" in main|ldp|dpsgd) ;; *) echo "unknown stage: $STAGE"; exit 1;; esac
[ -f .venv/bin/activate ] && source .venv/bin/activate
mkdir -p logs
START=$(ls logs/${STAGE}_w*.log 2>/dev/null | sed -E 's/.*_w([0-9]+)\.log/\1/' | sort -n | tail -1)
START=$(( ${START:--1} + 1 ))
for i in $(seq "$START" $((START + N - 1))); do
  nohup python -u "scripts/run_${STAGE}.py" --worker-id "$i" --device "$DEV" --threads "$THREADS" > "logs/${STAGE}_w${i}.log" 2>&1 &
  echo "worker $i ($STAGE, $DEV) pid $!  -> logs/${STAGE}_w${i}.log"
  sleep 20   # stagger start-up
done
echo "Progress: bash scripts/status.sh   |   Stop: pkill -f scripts/run_${STAGE}.py"
