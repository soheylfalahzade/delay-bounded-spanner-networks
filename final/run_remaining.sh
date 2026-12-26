#!/usr/bin/env bash
# All remaining stages, then commit and push. Resumable: rerun the same command.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
renice -n 19 $$ >/dev/null

cores=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)
ram=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
w=$(( cores - 2 )); r=$(( (ram - 6) / 2 ))
(( r < w )) && w=$r; (( w > 10 )) && w=10; (( w < 1 )) && w=1
w=${WORKERS:-$w}
echo "available RAM=${ram}GB workers=$w"

python -m unittest tests.test_remaining tests.test_segment_faults
python final/select_osm.py >/dev/null
python final/select_osm.py --min-nodes 901 --max-nodes 1500 --dir cache_osm_large >/dev/null

save() {   # commit whatever the finished stage produced
  git add final/remaining.py final/run_remaining.sh tests/test_remaining.py \
          results/remaining/*.csv results/remaining/REPORT.md paper/tables_extra.tex
  git diff --cached --quiet || git commit -q -m "$1"
}
for stage in baselines crisis runtime; do
  echo "=== $stage"
  python final/remaining.py "$stage" --workers "$w"
  python final/remaining.py report >/dev/null
  save "Add $stage results"
done
cat results/remaining/REPORT.md
git push || echo "PUSH FAILED (network). Results are committed; run: git push"
