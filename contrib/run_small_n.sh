#!/bin/sh
# Sizes the paper already covers (n <= 12), rerun gate by gate with the same seeds: L = 2n reproduces the stored
# values and adds per-circuit statistical errors; L = 4n is new at these sizes. Minutes for n <= 10, about half an
# hour on two threads for n = 12, L = 4n.
#   PY=.venv/bin/python W=2 sh contrib/run_small_n.sh
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}; W=${W:-2}; OUT=contrib/data/fixed_haar_gatewise_small_n_2026-12-09.jsonl
for n in 4 6 8 10; do
  for mult in 1 2 4; do $PY contrib/run_floquet_sv.py $n $((mult*n)) 12 --workers "$W" --out "$OUT" > /dev/null; done
done
$PY contrib/run_floquet_sv.py 12 48 12 --workers "$W" --out "$OUT" > /dev/null
$PY contrib/run_floquet_sv.py 12 12 12 --workers "$W" --out "$OUT" > /dev/null
echo "# $(date '+%F %T') small-n queue finished" >&2
