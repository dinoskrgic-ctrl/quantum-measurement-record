#!/bin/sh
# Production queue of the fixed Haar brickwork runs beyond n = 12. Resumable: circuits already in the output file
# are skipped, so the script can be stopped and restarted.
#   PY=.venv/bin/python W=8 sh contrib/run_production.sh
# History: the first version of the queue (W=10) ran 12 24, 14 28, 14 56 and 16 32 and was stopped on 2026-12-09 06:46
# during the first 16 64 circuit. It was restarted in the order below: the L = n runs at n = 14 and 16 were dropped,
# and ring circuits at n = 16 were added, after the n = 16 result at L = 2n (see RESULTS.md).
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}; W=${W:-8}; D=contrib/data
OUT=$D/fixed_haar_gatewise_2026-12-09.jsonl
run() { echo "# $(date '+%F %T') start: $*" >&2; $PY contrib/run_floquet_sv.py "$@" --workers "$W" --out "$OUT" --raw $D/raw > /dev/null; }
chk() { echo "# $(date '+%F %T') start (check): $*" >&2; $PY contrib/run_floquet_sv.py "$@" --workers "$W" --out $D/validation/precision_check.jsonl --raw $D/raw > /dev/null; }
ring() { echo "# $(date '+%F %T') start (ring): $*" >&2; $PY contrib/onestep.py ringsim "$@" --mult 2 --workers "$W" > /dev/null; }

run 12 24 12                 # same seeds as v6/data: must reproduce the stored n = 12 values
run 14 28 12                 # n = 14, L = 2n
chk 14 28 2 --dtype c64      # single precision on the same trajectories (seeds 1, 2), for the n = 18 runs
run 14 56 12                 # n = 14, L = 4n
run 16 32 12                 # n = 16, L = 2n
chk 16 32 1 --dtype c64
run 16 64 12                 # n = 16, L = 4n
run 18 36 6  --dtype c64     # n = 18 in single precision, L = 2n
ring 16 1 6                  # ring circuits (one more gate on qubits (n-1, 0)) at n = 16, L = 2n, double precision
run 18 72 3  --s0 3 --dtype c64   # n = 18, L = 4n: seed 3 first (one-step prediction 1.106), then the other seeds
run 18 72 6  --dtype c64
ring 16 7 12
run 18 36 12 --dtype c64
run 18 72 12 --dtype c64
echo "# $(date '+%F %T') queue finished" >&2
