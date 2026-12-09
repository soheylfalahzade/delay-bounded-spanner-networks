#!/usr/bin/env bash
# Three checks, one after the other (offline once the caches exist). Each step logs to logs_final/ and a failing step
# does not stop the next one. Run from ~/repo with the venv active:  bash extensions/run_final_checks.sh
cd "$(dirname "$0")/.."
mkdir -p logs_final
export OUTER=3000
stamp() { echo "[$(date +%H:%M:%S)] $*"; }

stamp "1/3  Isfahan: where are the disc cuts and what do they cut off?"
CITIES=Isfahan,Tehran ACC=200 RMAX=300 python -u extensions/run_cuts.py 2>&1 | grep --line-buffered -v "^\[network\]" | tee logs_final/1_cuts.txt

stamp "2/3  optimality gap on small windows (exact MILP lower bound), Manhattan/Tokyo/Tehran/Yazd"
CITIES=Manhattan,Tokyo,Tehran,Yazd W=800 TSEC=300 python -u extensions/run_gap.py 2>&1 | grep --line-buffered -v "^\[network\]" | tee logs_final/2_gap.txt

stamp "3/3  congestion-free certificates (no synthetic hourly profile): multiplier statistics, then MU sweep"
python -u extensions/mult_stats.py 2>&1 | grep --line-buffered -v "^\[network\]" | tee logs_final/3a_multipliers.txt
for MU in 1.0 1.5 2.0 3.0; do
  stamp "   MU=$MU  (t=3.0, so static stretch 3.0/MU)"
  STATIC=1 MU=$MU TS=3.0 RADII=150 CITIES=Manhattan,Tokyo,Cairo,Yazd python -u extensions/run_e6.py 2>&1 | grep --line-buffered -v "^\[network\]" | tee logs_final/3b_static_mu$MU.txt
done
python extensions/make_static_table.py | tee logs_final/3c_static_table.txt
stamp "done. Logs: logs_final/   JSON/CSV: results/extensions/"
