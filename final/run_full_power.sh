#!/usr/bin/env bash
# Pending baseline comparison on every logical core, then commit and push.
# Resumable: after any interruption run the same command again.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

ram=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
threads=$(nproc --all)
by_ram=$(( (ram - 3) * 2 / 3 ))            # about 1.5 GB per worker
w=$(( threads < by_ram ? threads : by_ram ))
(( w < 1 )) && w=1
w=${WORKERS:-$w}
echo "logical cores=$threads  available RAM=${ram}GB  workers=$w"

python -m unittest tests.test_cdg
python final/select_osm.py >/dev/null
python final/select_osm.py --min-nodes 901 --max-nodes 1500 --dir cache_osm_large >/dev/null
python final/cdg.py --workers "$w"

git add final/cdg.py final/run_full_power.sh tests/test_cdg.py results/cdg_baseline.csv
git diff --cached --quiet || git commit -q -m "Add Cen-Duan-Gu round-trip baseline"
git push || echo "PUSH FAILED (network). Results are committed; run: git push"
