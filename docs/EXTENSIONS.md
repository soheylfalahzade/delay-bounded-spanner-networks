# Extension: a certified backbone for response bases and critical sites

This document records an exploratory extension of the delay-bounded spanner work. It asks a narrower question
than the all-pairs spanner of sections 2-5: **if only paths from response bases to a small set of critical sites
must stay within a delay bound, how large is the protected subnetwork, and does it survive region failures?**

Everything here runs on top of `run_spanner_benchmark.py` (same graphs, same 24-hour travel-time model).
**The hourly travel times are the repository's synthetic congestion model, not measurements** (see sections 5h and 5i
for the comparison with measured speeds and the severity sensitivity). Only hours 4 and 17 are certified in the fault
experiments, only the base-to-site direction is protected, and the stretch is t = 1.5 unless stated.

## Relation to existing sections

Sections 5l, 5v, 5x and 5y study region faults, all-disc faults, disconnection versus stretch and budget versus coverage
for the **all-pairs** spanner, and 5p measures response times from **farthest-point** bases. This extension differs in
three ways: only base-to-site pairs are protected, bases and sites come from OpenStreetMap tags, and the repair step
produces a certificate for the whole node-centred disc family rather than a spanner for sampled faults.

## Setting and definitions

- Bases: OpenStreetMap `amenity=fire_station | ambulance_station` inside the central 1500 m (at most 6; if none,
  3 farthest-point bases). Sites: `amenity=hospital | clinic | police | school` snapped to the nearest node within 150 m.
  OSM tagging is incomplete, so some cities have only one base. Counts are in the tables.
- Terminal backbone `H`: a subset of arcs with `dist_H(b, v, h) <= t * dist_G(b, v, h)` for every base `b`, site `v`,
  hour `h`. Construction (`extensions/terminal_spanner.py`): for each (base, hour) walk the shortest-path tree in order
  of distance; if `v` already meets the bound, skip it, otherwise add its tree-parent arc. The parent was processed earlier,
  so the bound holds for it, and adding the arc gives `dist_H(b,v) <= t*d(b,p)+w <= t*d(b,v)` because `t >= 1`.
  An independent Dijkstra re-check (`verify_terminal`) found 0 violations in every run.
  (The version for a site set walks the whole tree path to each violating site: `extensions/run_e1c_lib.py`.)
- Region fault: all arcs with an endpoint inside a disc of radius R (150 or 300 m). The fault family used for the
  certificate is **all discs centred at any node**. Pairs whose base or site lies inside the disc, or that the disc
  disconnects in `G - F`, are skipped.
- Certified backbone (`extensions/run_e6.py`): start from `H`; for every fault that closes a backbone arc, add the
  shortest path in `G - F` of every violated (base, site) pair. Adding arcs never breaks a satisfied constraint, so one
  pass certifies the whole family; a second full scan re-verifies it (residual 0). The size is a greedy upper bound;
  there is no lower bound yet.
- Baseline: greedy arc-disjoint pair per (base, site, hour): shortest path plus the shortest path avoiding its arcs.
  It is a heuristic (not the optimal Suurballe pair) and has no guarantee against region faults.
- Structure (`extensions/run_e7c.py`): `lambda` = number of arc-disjoint base-to-site paths (cap 3);
  `rho` = smallest node-centred disc radius whose closure leaves no base-to-site path. Endpoints are treated as areas:
  they are moved to the nearest node of the largest biconnected component (<= 400 m) and discs stay >= 200 m away from them.
  `rho` was validated against exhaustive search on 15 pairs of a synthetic network (no mismatches).

## Which results to use

| Experiment | Script | Graph | Status |
|---|---|---|---|
| Base-to-all and base-to-site sizes | `run_e1.py`, `run_e1b.py`, `run_e1c.py`, `run_e1d.py` | 1500 m crop | exploratory, superseded |
| Single-arc fault | `run_e4.py` | 1500 m crop | exploratory, superseded |
| Sampled region faults | `run_e5.py` | 1500 m crop | exploratory, superseded |
| **Certified region-fault backbone** | `run_e6.py` (`OUTER=3000`) | 3000 m graph, pairs/faults in central 1500 m | **main** |
| **Pair resilience (lambda, rho)** | `run_e7c.py` (`OUTER=3000 ACC=200`) | 3000 m graph | **main** |
| Crop diagnostic | `run_diag.py` | 1500 m crop | explains why the crop results are superseded |

The 1500 m crop removes by-pass routes outside the crop and the crop boundary creates artificial cuts, so sizes and
vulnerabilities from the crop runs are biased and should not be quoted. In particular, ratios of arcs are only
comparable when the arc counts are given (denominators differ between 1500 m and 3000 m graphs).

## Results (3000 m graphs, `results/extensions_final/`)

Arcs are directed arcs of the OSM drive graph. `ratio` = certified / backbone arcs.
Certificate residual on the whole fault family is 0 by construction (re-verified by a second scan).

| city | bases | sites | arcs | backbone | certified 150 m | certified 300 m | ratio 150 | disjoint-pair baseline | baseline breaks (150/300 m) | held-out breaking after (150/300) |
|---|---|---|---|---|---|---|---|---|---|---|
| Yazd | 1 | 28 | 26028 | 365 (1.4%) | 1367 (5.3%) | 1394 (5.4%) | 3.75 | 1006 (3.9%) | 6% / 13% | 1% / 1% |
| Tehran | 3 | 106 | 18905 | 998 (5.3%) | 2021 (10.7%) | 2283 (12.1%) | 2.03 | 1910 (10.1%) | 4% / 9% | 0% / 0% |
| Isfahan | 2 | 45 | 41977 | 744 (1.8%) | 1756 (4.2%) | 2014 (4.8%) | 2.36 | 916 (2.2%) | 7% / 14% | 0% / 0% |
| Manhattan | 6 | 79 | 3496 | 526 (15.0%) | 977 (27.9%) | 1099 (31.4%) | 1.86 | 1190 (34.0%) | 1% / 4% | 0% / 2% |
| Tokyo | 3 | 100 | 13566 | 677 (5.0%) | 1704 (12.6%) | 2041 (15.0%) | 2.52 | 1731 (12.8%) | 7% / 16% | 2% / 0% |
| Cairo | 1 | 25 | 31719 | 332 (1.0%) | 1093 (3.4%) | 1257 (4.0%) | 3.29 | 884 (2.8%) | 4% / 8% | 0% / 0% |

"Held-out" = 100 discs centred at random arc midpoints (not nodes) inside the central 1500 m; with 100 discs a zero
count only bounds the failure rate to a few percent.

| city | pairs | lambda >= 3 | pairs cut by a disc <=150 m | <=300 m | <=600 m | none <=600 m | median finite rho (m) |
|---|---|---|---|---|---|---|---|
| Yazd | 28 | 100% | 7.7% | 7.7% | 11.5% | 88.5% | 0.0 |
| Tehran | 315 | 100% | 12.8% | 18.2% | 19.5% | 80.5% | 137.4 |
| Isfahan | 88 | 100% | 17.2% | 59.8% | 62.1% | 37.9% | 236.0 |
| Manhattan | 474 | 100% | 1.1% | 1.1% | 1.1% | 98.9% | 0.0 |
| Tokyo | 297 | 100% | 2.9% | 2.9% | 2.9% | 97.1% | 0.0 |
| Cairo | 25 | 96% | 8.0% | 8.0% | 12.0% | 88.0% | 0.0 |

`rho = 0` means that closing a single intersection disconnects the pair although at least three arc-disjoint paths
exist (arc-connectivity overstates protection; the vertex cut is the binding one). Cities with one base have only 22-28 pairs.

### What the results do and do not show

- A backbone that protects only paths from bases to a few dozen sites is 1-15% of the arcs (the all-pairs runs in `extensions/run_e1.py` kept 91-98% of the arcs at t = 1.25-3 on the
  1500 m crops; see section 4 for the repository's main all-pairs results), but it is fragile: it must be repaired to survive region faults.
- A certificate for every node-centred disc of 150 or 300 m costs 1.9-3.8 times the unrepaired backbone
  (3.4-31% of the arcs). The disjoint-pair heuristic costs 0.8-1.9 times as much as the certificate and fails on
  1-16% of the disc faults; so the guarantee is worth a modest premium, not a large saving.
- Pairs that some disc of at most 300 m disconnects are outside the guarantee (Table 2); in Isfahan this is 60% of the
  pairs. Whether that is the river crossings or incomplete OSM data has not been checked.

## Limitations

- Travel times are synthetic; only hours 4 and 17 are certified; one direction (base to site) only.
- The certificate covers the family "discs of radius R centred at a node", not every possible region.
- The certified size is a greedy upper bound; no lower bound or optimality gap is available for these instances.
- Few bases per city (OSM tagging), small pair counts for one-base cities, no confidence intervals.
- Faults that disconnect a pair in `G - F` are skipped, so the guarantee is conditional on the pair surviving.
- `extensions/run_e6.py` has a congestion-free mode (`STATIC=1 MU=1.5 TS=3.0`: weights in `[ff, MU*ff]`, equivalent to a
  static stretch `TS/MU`); it was run on the 1500 m crop only.

## Reproduce

```bash
python -m unittest discover -s tests -v                                   # includes tests/test_emergency_backbone.py
# first run needs network (OSM graphs of 3000 m and base/site tags); afterwards everything is cached
OUTER=3000 CITIES=Yazd,Manhattan python extensions/run_e6.py
OUTER=3000 CITIES=Tehran,Tokyo,Cairo,Isfahan python extensions/run_e6.py   # hours; keep the console logs
OUTER=3000 ACC=200 python extensions/run_e7c.py
python extensions/make_tables.py e6_outer_log.txt e6_outer_log2.txt        # tables above
```

`run_e6.py` writes one JSON per invocation and the second invocation overwrites the first, so the tables are built from
the console logs (`results/extensions_final/logs/`). The graph pickles (`results/graph_cache/*.pkl`) and the cached OSM
tags (`results/poi_cache/`) are not tracked; they are rebuilt from OpenStreetMap on the first run.

Data: OpenStreetMap contributors, ODbL.


#### Additional findings (pocket cuts, optimality gap, congestion-free certificate)

**Pocket cuts.** Pairs with finite node-centred cut radius rho <= 300 m are pocket endpoints, not a general backbone weakness. Tehran: 54 pairs, all pockets (small side 2-12 nodes). Isfahan: 52 pairs, all pockets; 35 share one cut point (32.66174, 51.68397, rho ~ 236 m). In that group 34 of 35 pairs have the *base* inside the ~99-node pocket (base node 3181193706) and the destination on the large side. Over all 52 Isfahan pairs the base is on the small side in 34 and the destination in 18. No city cut separates two large sides; the "river bridge" hypothesis was rejected. Edge connectivity >= 3 does not imply protection, since a single intersection (node cut) can disconnect a pair.

**Optimality gap on windows** (800 m windows, 8 destinations, one base, hour 17, t = 1.5, R = 150 m; MILP solved to optimality, exact optimum). Greedy repair vs. exact optimum, and after reverse-delete pruning (best of two orders):

| City | window nodes | greedy | pruned | exact optimum | greedy/opt | pruned/opt |
|---|---|---|---|---|---|---|
| Manhattan | 125 | 69 | 63 | 60 | 1.15 | 1.05 |
| Tokyo | 404 | 208 | 182 | 165 | 1.26 | 1.10 |
| Tehran | 500 | 220 | 183 | 161 | 1.37 | 1.14 |

Limits: small windows, one base, one hour, one radius. Yazd window too large for MILP within the time limit.

**Congestion-free interval certificate** (weights anywhere in [ff, mu*ff]; sufficient condition equals static stretch t/mu on free-flow time; t = 3, R = 150 m; certificate edge counts for mu = 1 / 1.5 / 2 / 3):

| City | certificate edges | backbone edges | baseline |
|---|---|---|---|
| Cairo | 1024 / 1024 / 1040 / 1546 | 332 | 748 |
| Manhattan | 859 / 856 / 912 / 1091 | 393 / 472 / 486 / 652 | 951 |
| Tokyo | 1591 / 1644 / 1691 / 2220 | 637 / 640 / 676 / 758 | 1436 |
| Yazd | 1368 / 1368 / 1370 / 1730 | 378 | 687 |

Held-out test (100 discs) after repair: <= 3% failures. Size at mu = 2 is close to the hourly synthetic certificate at t = 1.5. mu = 2 does not cover the synthetic-model maximum (~5.5) or the Manhattan 99th percentile (2.86); mu must be calibrated from measured data.

Synthetic travel-time multipliers (tt/free_flow): median 1.06-1.09, 95th percentile 1.38-1.87, 99th 1.70-2.86, max 5.14-5.56 (hour 17); hour 4 at most 1.10.
