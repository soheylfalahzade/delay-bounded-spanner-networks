# Code status of `extensions/`

Labels: **main** = results reported in README section 5z; **support** = library or table helper used by main scripts; **exploratory** = alternative experiment kept for reproducibility, not cited as a result; **superseded** = replaced by a later script (reason given).

| File | Status | Purpose / note |
|---|---|---|
| `terminal_spanner.py` | support | Shortest-path-tree terminal spanner, independent verifier, farthest-point base selection |
| `run_e1c_lib.py` | support | Target-set spanner and verifier |
| `run_e1d_helpers.py` | support | OSM point-of-interest fetch (disk cache) and snapping |
| `e7_lib.py` | support | Reachability, minimum-disc cut search, core snapping |
| `run_e6.py` | **main** | Certified region-fault backbone: all discs of radius R at every node, repair, independent rescan, held-out discs, disjoint-path baseline, interval mode |
| `run_e7c.py` | **main** | Edge connectivity and minimum node-centred cut radius |
| `run_cuts.py` | **main** | Location and size of disc cuts |
| `run_gap.py` | **main** | Exact optimum (MILP) vs greedy repair vs pruning on windows |
| `mult_stats.py` | support | Travel-time multiplier statistics of the synthetic model |
| `make_tables.py`, `make_static_table.py` | support | Summary tables from logs and JSON |
| `run_final_checks.sh` | support | Final batch: cuts, gap, multipliers, interval runs |
| `run_e1.py`, `run_e1b.py`, `run_e1c.py`, `run_e1d.py`, `run_e4.py`, `run_e5.py`, `run_diag.py` | superseded | Run on the 1500 m graph only; truncation removes bypass routes and biases required size and vulnerability. Replaced by `run_e6.py` on the 3000 m graph |
| `run_e7.py`, `run_e7b.py` | superseded | Structural runs without core snapping or accessibility radius; replaced by `run_e7c.py` |
| `run_e2.py`, `learned_intervals.py`, `robust_certificate.py` | exploratory | Learned travel-time intervals with conformal calibration; synthetic data only |
| `run_e3.py`, `monitoring_sets.py` | exploratory | Distance-based monitoring sets; large monitor sets and weak guarantees |

Result files `results/extensions_final/e1*`, `e4*`, `e5*` come from superseded scripts and are not comparable with `e6*`, `e7c*`, `cuts_*`, `gap_*`.

`make_figures.py` (support): figures and the synthetic disc-fault animation for README section 5z; values are copied from the logged tables.

`make_figures.py` (support): figures and the synthetic disc-fault animation for README section 5z; values are copied from the logged tables.
