# Round-trip t-spanners with an optional one-way cap

## Definitions
Hour by hour on a strongly connected digraph G with positive weights, `d` = travel-time distance and
`rt(x,y) = d(x,y) + d(y,x)`. H (arc subset) is a round-trip t-spanner if `rt_H <= t rt_G` for all pairs.
It is a (beta,t)-spanner if additionally `d_H <= beta d_G` for all pairs.

## Propositions
**R1.** A one-way t-spanner is a round-trip t-spanner (add the two inequalities). The converse is false.
Hence the smallest round-trip spanner is no larger than the smallest one-way spanner.

**R2 (scope).** If u, v are in different strongly connected components, `rt_G(u,v)` is infinite and the
condition imposes nothing, so such arcs could be discarded. All experiments use the largest component.

**R3 (an arc-by-arc test is unsound).** Checking `rt_H(u,v) <= t rt_G(u,v)` only for arcs (u,v) does not
imply the all-pairs condition. Arcs (tail, head, weight): (0,2,4) (0,3,1) (1,2,1) (1,3,4) (2,0,4) (2,3,1)
(3,0,8) (3,1,1); H omits (0,3) and (2,0); t = 2. All arc tests pass, but `rt_G(0,1) = 7`, `rt_H(0,1) = 16`.

**R4 (one-way stretch).** If H is a round-trip t-spanner then
`d_H(x,y) <= t rt_G(x,y) - d_H(y,x) <= t d_G(x,y) + (t-1) d_G(y,x)`, i.e. the one-way stretch is at most
`t + (t-1) d_G(y,x)/d_G(x,y)`. It is therefore not bounded by a function of t alone for asymmetric pairs.

**R5 (single-pass minimality).** Delete arcs one at a time, accepting a deletion only if the (beta,t)
condition still holds. The result is inclusion-minimal.
*Proof.* Let e be rejected when the arc set was H_i. The final set H is a subset of H_i, so all distances
in H - e are at least those in H_i - e; the violated inequality stays violated. QED

**Implementation lemma.** If `d(s,a) + w(a,b) > d(s,b)`, no shortest path from s uses (a,b), so deleting it
leaves row s unchanged. Only the other rows are recomputed. Equality is tested with relative tolerance 1e-9.

Worst-case cost: O(|E| T |V|) Dijkstra runs (T distinct hours); memory O(T |V|^2).

## Method variants
* `greedy_oneway_repo`: existing forward greedy (baseline).
* `minimal_oneway`: reverse deletion with the one-way condition (same algorithm, so comparisons isolate the constraint).
* `minimal_roundtrip`: reverse deletion from G with the round-trip condition.
* `roundtrip_from_oneway` (recommended): starts from `minimal_oneway`; its arc set is a subset by construction.
Orders: longest arc first and three random orders.

## Data
`metrla`: measured weekday-median hourly speeds on the sensor graph (195 nodes, 1,453 arcs after
restriction). `synthetic_*`: the repository generator. **Neither is an OSM road network.**

## Results
Arcs saved against `minimal_oneway` (percentage points, same order; median, t = 1.5 / 2 / 3):

| network | minimal_roundtrip | roundtrip_from_oneway |
|---|---|---|
| metrla | 2.9 / -1.5 / -2.2 | 6.3 / 4.9 / 3.5 |
| synthetic Manhattan | 8.2 / 11.3 / 10.5 | 8.2 / 10.7 / 9.9 |
| synthetic Tokyo | 7.4 / 10.2 / 12.0 | 7.4 / 10.2 / 9.4 |
| synthetic Yazd | 8.2 / 10.2 / 11.0 | 8.2 / 10.2 / 9.0 |

* Cold-start round-trip deletion can end up larger than the one-way result (negative entries): smaller
  feasible optimum does not imply a smaller heuristic output. The warm start cannot.
* The price is one-way travel: on METR-LA the worst one-way stretch reaches 28.9 (warm) and 108.9 (cold).
* The existing greedy is within 2 points of `minimal_oneway`.

Frontier with one-way cap beta (arcs kept %, longest-first; "share" = part of the uncapped saving retained):

| network | t | beta=t | beta=1.5t | beta=2t | uncapped | share 1.5t % | share 2t % |
|---|---|---|---|---|---|---|---|
| metrla | 1.5 | 32.2 | 26.0 | 25.6 | 25.6 | 93.8 | 100.0 |
| metrla | 2.0 | 25.9 | 22.0 | 21.5 | 21.3 | 83.8 | 95.6 |
| metrla | 3.0 | 22.0 | 19.3 | 18.9 | 18.7 | 81.6 | 91.8 |
| synthetic_Manhattan | 1.5 | 90.4 | 83.5 | 82.2 | 82.2 | 83.7 | 100.0 |
| synthetic_Manhattan | 2.0 | 82.8 | 73.2 | 72.2 | 72.2 | 90.5 | 100.0 |
| synthetic_Manhattan | 3.0 | 70.9 | 65.3 | 62.6 | 62.6 | 67.3 | 100.0 |
| synthetic_Tokyo | 1.5 | 90.7 | 84.2 | 83.3 | 83.3 | 88.4 | 100.0 |
| synthetic_Tokyo | 2.0 | 83.1 | 74.0 | 73.1 | 73.0 | 89.8 | 98.3 |
| synthetic_Tokyo | 3.0 | 71.4 | 65.6 | 63.0 | 63.0 | 69.4 | 100.0 |
| synthetic_Yazd | 1.5 | 92.3 | 84.5 | 84.0 | 84.0 | 94.1 | 100.0 |
| synthetic_Yazd | 2.0 | 82.3 | 72.4 | 71.9 | 71.9 | 95.3 | 100.0 |
| synthetic_Yazd | 3.0 | 68.9 | 63.7 | 61.3 | 61.3 | 68.1 | 100.0 |

On METR-LA and the synthetic networks, beta = 2t retains at least 91 % of the saving. This does not carry over to the OSM networks; see results/ANALYSIS.csv.

## Limitations
* Minimal is not minimum; no approximation ratio or size bound is claimed.
* Each hour is treated separately. Outbound and return trips in **different** hours are not covered.
* Not combined with the interval (calibration) or disc-fault certificates; R3 shows that an edge-wise
  extension is not automatic for round trips.
* Dense all-pairs matrices; only networks up to a few hundred nodes were run here.
* One measured dataset; synthetic networks otherwise. Related work was not searched for this note.

## Reproduce
```bash
python -m unittest tests.test_roundtrip -v
python roundtrip/roundtrip_spanner.py metrla            # also: synthetic:Yazd, path/to/graph.pkl
python roundtrip/roundtrip_spanner.py metrla --frontier 1 1.5 2 3 1e9
python roundtrip/summarize.py
```
