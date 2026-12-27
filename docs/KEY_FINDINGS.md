# Key findings (extension modules)

Scope for all items: OpenStreetMap road topology with a **parametric** hourly congestion model.

1. **Round-trip sparsification.** Replacing the one-way by the round-trip condition removes additional
   arcs on every one of 29 networks. City-level median saving (28 cities): 5.1, 7.9 and 7.0 percentage
   points at t = 1.5, 2, 3 (Holm-adjusted p < 1e-7). The comparison uses the same deletion procedure,
   with the round-trip run started from the one-way solution.
2. **The price is one-directional travel.** The one-way stretch of a round-trip spanner is not bounded by
   t: its median worst case over networks is 16, 34 and 47, with a maximum of 279. A one-way cap
   beta = 2t retains a median of 80-84 % of the saving (minimum over networks: 20 %).
3. **Near-optimal one-way solutions.** On 18 networks, the reverse-delete heuristic exceeded the MILP
   optimum by at most 0.74 % (median 0 %) in the 51 of 54 cases where optimality was proven; the other
   three (all t = 3) exceeded the path-enumeration cap. This says nothing about round-trip optimality.
4. **Robustness must be designed in.** With 150 m discs (node-based fault model), spanners built without
   faults are violated by a median of 13, 31 and 56 % of random discs; certifying node-centred discs
   lowers this to 1.0, 2.5 and 3.1 %, but not to zero.
5. **Negative result.** The provable 2-rho cover condition protects against arbitrary discs but removes
   essentially no arcs (median retention 100 % at rho = 150 m).

6. **Emergency response is worse on round-trip spanners.** Under 150 m segment faults, the median 95th
   percentile of the base-site-base time ratio is 1.15, 1.35 and 1.56 (round trip) against 1.01, 1.06 and
   1.18 (one-way) at t = 1.5, 2, 3. A cap beta = 2t narrows but does not close the gap.
7. **Scaling is a limitation.** Reverse-deletion time grows empirically about as arcs^3 (95 % intervals
   [2.66, 3.80] one-way, [2.48, 3.40] round trip; 29 networks, 266-3131 arcs).

The cubic growth above is that of the dense engine. For the one-way condition, final/fast.py returns the same arc set with local witness searches (see results/speedup.csv). No such speed-up is available for round trips.
