# Summary tables (generated)

Synthetic hourly travel times (hours 4 and 17 only), forward direction, t=1.5, OSM graphs of 3000 m radius,
pairs/faults inside the central 1500 m. Certificate = node-centred disc family at the given radius.

## E6: certified region-fault-tolerant backbone vs baselines

| city | bases | sites | arcs | backbone | certified 150 m | certified 300 m | ratio 150 | disjoint-pair baseline | baseline breaks (150/300 m) | held-out breaking after (150/300) |
|---|---|---|---|---|---|---|---|---|---|---|
| Yazd | 1 | 28 | 26028 | 365 (1.4%) | 1367 (5.3%) | 1394 (5.4%) | 3.75 | 1006 (3.9%) | 6% / 13% | 1% / 1% |
| Tehran | 3 | 106 | 18905 | 998 (5.3%) | 2021 (10.7%) | 2283 (12.1%) | 2.03 | 1910 (10.1%) | 4% / 9% | 0% / 0% |
| Isfahan | 2 | 45 | 41977 | 744 (1.8%) | 1756 (4.2%) | 2014 (4.8%) | 2.36 | 916 (2.2%) | 7% / 14% | 0% / 0% |
| Manhattan | 6 | 79 | 3496 | 526 (15.0%) | 977 (27.9%) | 1099 (31.4%) | 1.86 | 1190 (34.0%) | 1% / 4% | 0% / 2% |
| Tokyo | 3 | 100 | 13566 | 677 (5.0%) | 1704 (12.6%) | 2041 (15.0%) | 2.52 | 1731 (12.8%) | 7% / 16% | 2% / 0% |
| Cairo | 1 | 25 | 31719 | 332 (1.0%) | 1093 (3.4%) | 1257 (4.0%) | 3.29 | 884 (2.8%) | 4% / 8% | 0% / 0% |

Arcs are directed arcs of the OSM drive graph. 'ratio 150' = certified / backbone arcs.
Certificate residual on the whole fault family is 0 by construction (re-verified by a second scan).

## E7c: structural resilience of base->site pairs (endpoints snapped to the biconnected core, 200 m access margin)

| city | pairs | lambda>=3 (arc-disjoint) | pairs cut by a disc <=150 m | <=300 m | <=600 m | none <=600 m | median finite rho (m) |
|---|---|---|---|---|---|---|---|
| Yazd | 28 | 100% | 7.7% | 7.7% | 11.5% | 88.5% | 0.0 |
| Tehran | 315 | 100% | 12.8% | 18.2% | 19.5% | 80.5% | 137.41538807096896 |
| Isfahan | 88 | 100% | 17.2% | 59.8% | 62.1% | 37.9% | 236.00156819610436 |
| Manhattan | 474 | 100% | 1.1% | 1.1% | 1.1% | 98.9% | 0.0 |
| Tokyo | 297 | 100% | 2.9% | 2.9% | 2.9% | 97.1% | 0.0 |
| Cairo | 25 | 96% | 8.0% | 8.0% | 12.0% | 88.0% | 0.0 |

rho = smallest node-centred disc radius whose closure disconnects the pair; rho=0 means one intersection suffices
(vertex cut), although arc-connectivity is >= 3. Small sample for 1-base cities (22-28 pairs).

## Caveats
- Hourly travel times are synthetic; only hours 4 and 17 are certified; forward direction only.
- Certified size is a greedy upper bound; no lower bound / optimality gap yet.
- Faults that disconnect a pair in G-F are skipped (see E7c for how many pairs are exposed).
- OSM station tagging is incomplete (1-6 bases per city).
- Isfahan: large share of pairs cut by a disc <=300 m; cause (river/bridges vs data) not verified.
