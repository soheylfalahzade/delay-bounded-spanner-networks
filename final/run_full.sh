#!/usr/bin/env bash
# Disc-radius sensitivity, larger networks, pooled analysis. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CORES=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)
RAM_GB=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
W_SMALL=$(( CORES > 1 ? CORES - 1 : 1 ))
W_LARGE=$(( (RAM_GB - 6) / 3 ))          # about 3 GB per large job
(( W_LARGE > W_SMALL )) && W_LARGE=$W_SMALL
(( W_LARGE < 1 )) && W_LARGE=1
echo "cores=$CORES ram=${RAM_GB}GB workers: small=$W_SMALL large=$W_LARGE"

python final/select_osm.py --dir cache_osm
for rho in 50 100 300; do
  python final/run_all.py --cache cache_osm --parts disc --rho "$rho" \
    --workers "$W_SMALL" --out "results/final_rho$rho"
done

python final/select_osm.py --min-nodes 901 --max-nodes 1500 --dir cache_osm_large
if ls cache_osm_large/*.pkl >/dev/null 2>&1; then
  python final/run_all.py --cache cache_osm_large --max-nodes 1500 \
    --workers "$W_LARGE" --out results/final_large
  ls cache_osm_large/*.pkl | xargs -P "$W_LARGE" -I{} \
    python roundtrip/roundtrip_spanner.py {} --frontier 1 1.5 2 3 1e9
fi
python final/analyze.py
