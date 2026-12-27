# Related work and novelty assessment (extension modules)

**Search depth.** A targeted web search (December 2026) reading abstracts and excerpts, not full papers.
It is not a systematic review. "Not found" means not found in this search, not "does not exist".
Read each cited paper before citing it. `docs/RELATED_WORK.md` covers the core method.

## Assessment

| Contribution in this repository | Closest prior work found | Verdict |
|---|---|---|
| Arc-wise certificate under interval weights (Thm. D1) | Min-max shortest paths under independent intervals reduce to upper bounds | Elementary; do not claim as new |
| Disc / segment faults | Region-fault tolerant spanners [1] | Fault concept is established; only the road-network evaluation is ours |
| Round-trip spanners | Round-trip metric and constructions with worst-case guarantees [2, 3] | Problem is classical; only the empirical study is ours |
| Round trip with a one-way cap beta | One-way guarantees appear inside some round-trip analyses [4] | No study of this trade-off found; verify before claiming |
| Local-witness reverse deletion | Distance caching [5], near-quadratic greedy [6], witness paths in dynamic spanners [7], shortcut caching [8] | Known technique; report as engineering |
| MILP optimum on whole networks | Path-based ILP [9]; column generation on road networks with over 16,000 nodes [10] | Not new, and far smaller than [10]; use as validation only |
| Any-hour round trips via S(x,y)+S(y,x) <= 0 | Not found | Elementary identity; state as a remark |
| Hourly (multi-metric) spanner of street networks | Decoupled and pairwise weighted spanners [10, 11] study separate cost and length, not hourly lengths | No direct match found; needs a deeper search |

## Positioning

Defensible: *a certified, reproducible empirical study of sparsifying street networks under hourly travel
times, comparing one-way and round-trip guarantees and measuring behaviour under disc faults.*

Not defensible on this evidence: a new fault model, a new round-trip spanner concept, a new speed-up
technique, or the first exact method on road networks.

## Gaps to close before submission

1. Compare round-trip sizes with a construction from [2] or [3].
2. State how segment faults relate to the model of [1] (theirs also removes intersecting edges; their
   setting is geometric spanners of point sets).
3. Cite [5]-[8] wherever the speed-up is described.
4. Search temporal and multi-metric spanner literature in bibliographic databases.

## References

1. M. A. Abam, M. de Berg, M. Farshi, J. Gudmundsson. Region-fault tolerant geometric spanners.
   *Discrete Comput. Geom.* 41 (2009) 556-582.
2. L. Roditty, M. Thorup, U. Zwick. Roundtrip spanners and roundtrip routing in directed graphs (SODA 2002;
   journal version 2008).
3. R. Cen, R. Duan, Y. Gu. Roundtrip spanners with (2k-1) stretch. ICALP 2020. arXiv:1911.12411.
4. Improved roundtrip spanners, emulators, and directed girth approximation. arXiv:2310.20473.
5. M. Farshi, J. Gudmundsson. Experimental study of geometric t-spanners. ESA 2005, 556-567.
6. P. Bose, P. Carmi, M. Farshi, A. Maheshwari, M. Smid. Computing the greedy spanner in near-quadratic
   time. *Algorithmica* 58 (2010) 711-729.
7. A simple dynamic spanner via APSP. arXiv:2408.11368.
8. Constructing doppelgangers of greedy geometric spanners in practice. SoCG 2026.
9. M. Sigurd, M. Zachariasen. Construction of minimum-weight spanners. ESA 2004.
10. F. Bokler, M. Chimani, H. Jasper, M. H. Wagner. Exact minimum weight spanners via column generation.
    arXiv:2406.19164.
11. E. Grigorescu, N. Kumar, Y.-S. Lin. Approximation algorithms for directed weighted spanners.
    arXiv:2307.02774.
