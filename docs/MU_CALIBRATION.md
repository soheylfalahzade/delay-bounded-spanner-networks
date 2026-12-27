# Calibration of the travel-time multiplier on METR-LA

## Data
207 loop detectors (Los Angeles highways), 34,272 five-minute records, 2012-03-01 to 2012-06-27.
8.11 % of readings are 0 and are treated as missing. The `.h5` file is verified by SHA-256.
Graph topology and lengths are those of `benchmarks/literature_benchmarks.load_metrla`
(1,515 arcs). It is a sensor graph, not a street network.

## Definitions
For arc e and coverage q: `L_e = Q_{1-q}(tt_e)`, `U_e = Q_q(tt_e)`, `mu_e = U_e / L_e`.
`static` uses one interval per arc; `hourly` uses one per arc and hour of day.

## Proposition (exact edge-wise certificate under interval travel times)
Let every arc weight lie independently in `[L_e, U_e]`, `L_e > 0`, and let t >= 1.
H is a t-spanner of G for every realisation w if and only if, for every arc e = (u,v) not in H,
`d_H^U(u,v) <= t L_e`.

**Proof.** *Sufficiency.* Fix w. For e not in H, `d_H^w(u,v) <= d_H^U(u,v) <= t L_e <= t w_e`;
for e in H, `d_H^w(u,v) <= w_e <= t w_e`. Summing these bounds along a shortest path of (G,w) and
using the triangle inequality in (H,w) gives `d_H^w <= t d_G^w` for all pairs.
*Necessity.* Suppose `d_H^U(u,v) > t L_e` for some e = (u,v) not in H. Set `w_e = L_e` and
`w_f = U_f` for f != e. Since e is not in H, `d_H^w(u,v) = d_H^U(u,v) > t L_e >= t d_G^w(u,v)`. QED

**Corollary (forced arcs).** If `d_{G-e}^U(u,v) > t L_e`, every robust t-spanner contains e.

For the hourly mode the statement applies separately to each hour (snapshot model).
With one common mu and `L = ff`, `U = mu ff`, the condition is a static stretch of `t/mu`.

## Results
Envelopes are fitted on the first 75 % of the record and evaluated on the last 25 %.
Held-out violations use every 37th snapshot; unobserved detour arcs take `U_e`.

| mode | q | t | median mu | max mu | arcs kept % | forced % | held-out coverage % | held-out violations % |
|---|---|---|---|---|---|---|---|---|
| static | 0.95 | 1.5 | 1.79 | 6.7 | 81.6 | 81.5 | 89.29 | 0.132 |
| static | 0.95 | 2 | 1.79 | 6.7 | 59.9 | 58.2 | 89.29 | 0.017 |
| static | 0.95 | 3 | 1.79 | 6.7 | 32.1 | 27.0 | 89.29 | 0.011 |
| hourly | 0.95 | 1.5 | 1.22 | 11.1 | 94.3 | 94.3 | 90.44 | 0.012 |
| hourly | 0.95 | 2 | 1.22 | 11.1 | 84.8 | 84.6 | 90.44 | 0.000 |
| hourly | 0.95 | 3 | 1.22 | 11.1 | 62.0 | 59.3 | 90.44 | 0.000 |
| static | 0.99 | 1.5 | 2.76 | 10.4 | 92.9 | 92.7 | 97.74 | 0.009 |
| static | 0.99 | 2 | 2.76 | 10.4 | 83.4 | 82.7 | 97.74 | 0.000 |
| static | 0.99 | 3 | 2.76 | 10.4 | 57.4 | 55.3 | 97.74 | 0.001 |
| hourly | 0.99 | 1.5 | 1.50 | 16.7 | 97.8 | 97.8 | 97.88 | 0.029 |
| hourly | 0.99 | 2 | 1.50 | 16.7 | 91.4 | 91.1 | 97.88 | 0.000 |
| hourly | 0.99 | 3 | 1.50 | 16.7 | 82.0 | 80.2 | 97.88 | 0.000 |
| static | 1 | 1.5 | 6.63 | 56.0 | 100.0 | 100.0 | 99.98 | n/a |
| static | 1 | 2 | 6.63 | 56.0 | 99.5 | 99.5 | 99.98 | 0.000 |
| static | 1 | 3 | 6.63 | 56.0 | 93.1 | 92.9 | 99.98 | 0.000 |
| hourly | 1 | 1.5 | 1.99 | 56.0 | 99.9 | 99.8 | 99.64 | 0.000 |
| hourly | 1 | 2 | 1.99 | 56.0 | 98.0 | 97.7 | 99.64 | 0.000 |
| hourly | 1 | 3 | 1.99 | 56.0 | 92.3 | 91.6 | 99.64 | 0.000 |

## Interpretation
- The strict worst case (q = 1) retains 92-100 % of the arcs: sparsification is largely lost.
- Retention is within 5.2 points of the forced-arc lower bound in every row, so it is driven
  mainly by the envelope and t, not by the greedy heuristic.
- The maximum multiplier at q = 1 (56) is set by the slowest single readings, which may be sensor
  artefacts; this has not been verified.
- The guarantee holds only for travel times inside the fitted envelope. Held-out coverage is below
  100 %, so it is not a guarantee for future traffic.
- Independent intervals are conservative: they admit speed combinations that may never co-occur.

## Scope
Not covered: NYC data, OSM street networks, time-dependent traversal between hourly slices.

## Reproduce
```bash
python -m pip install h5py
python -m unittest tests.test_mu_calibration -v
python calibration/mu_calibration.py
```
