# Disc faults, connectivity and dilation

## Setting
G = (V, A) is a finite digraph with node positions p: V -> R^2. Each arc e has a travel time
`w_e` in `[L_e, U_e]`, `0 < L_e <= U_e`. H is a spanning subgraph, t >= 1. A *fault* is a node set F;
`G - F` deletes F and all incident arcs. The disc family of radius rho is
`D_rho = { {x : |p(x) - c| <= r} : c in R^2, 0 <= r <= rho }`.
(Arcs that cross a disc without an endpoint inside survive. This is the node-based fault model.)

H is an *F-robust t-spanner* if for every F in the family F, every realisation w and all x, y not in F:
`d_{H-F}^w(x,y) <= t d_{G-F}^w(x,y)`.

## Theorem D1 (exact edge-wise characterisation)
For any fault family F: H is an F-robust t-spanner iff for every arc e = (u,v) not in H and every
F in F with u, v not in F:  `d_{H-F}^U(u,v) <= t L_e`.

**Proof.** (If) Fix F, w and x, y. If y is unreachable in G - F there is nothing to show. Otherwise
take a shortest x-y path P in (G - F, w). Both ends of every arc e of P lie outside F. If e is not in H,
`d_{H-F}^w(u,v) <= d_{H-F}^U(u,v) <= t L_e <= t w_e`; if e is in H, `d_{H-F}^w(u,v) <= w_e <= t w_e`.
Sum over P and apply the triangle inequality.
(Only if) Let e not in H and F with u, v outside F violate the condition. Set `w_e = L_e` and
`w_f = U_f` for f != e. Then `d_{H-F}^w(u,v) = d_{H-F}^U(u,v) > t L_e >= t d_{G-F}^w(u,v)`. QED

## Corollary D2 (forced arcs, monotonicity)
If `d_{G-e-F}^U(u,v) > t L_e` for some F in F avoiding u, v, then e belongs to every F-robust
t-spanner. The set of such arcs grows with F (hence with rho for D_rho) and shrinks as t grows.
*Proof.* H without e is a subgraph of G - e, so D1 is violated. A larger family only adds witnesses;
a larger t only removes them. QED

## Theorem D3 (connectivity: what Menger's theorem does and does not give)
Let e = (u,v) not in H, and let m be the maximum number of nodes of V \ {u,v} in a disc of radius rho.
Let k be the maximum number of internally node-disjoint u-v paths in H.

1. *Necessary.* If H is D_rho-robust with finite t, every disc that leaves v reachable from u in G
   leaves it reachable in H. (Immediate from the definition.)
2. *Sufficient for reachability.* If k > m, no disc in D_rho avoiding u, v separates u from v in H.
   *Proof.* u, v are non-adjacent in H (e is not in H). By Menger's theorem every u-v separator has at
   least k > m nodes, while such a disc removes at most m. QED
3. *No dilation bound follows.* For every k >= 1 and M > 1 take an arc u->v of length 1 and k
   disjoint u-v paths of length M, and let H omit the arc. H has k disjoint paths but dilation M. QED
4. *Large k does not give disc robustness.* Take paths u -> x_i -> v, i = 1..k, with all x_i inside one
   disc of radius rho away from u, v. Then k is arbitrary but that single disc separates u from v. QED

Consequently no function of (k, rho) alone bounds t.

## Theorem D4 (sufficient path certificate)
Suppose that for every arc e = (u,v) not in H there are u-v paths P_1..P_k in H, each of U-length at most
`t L_e`, such that no disc of D_rho avoiding u, v meets all of them. Then H is D_rho-robust.
**Proof.** Every admissible F misses some P_i, so `d_{H-F}^U(u,v) <= t L_e`. Apply D1. QED

The condition is not necessary: different faults may be served by paths not fixed in advance.

## Theorem D5 (from node-centred discs to arbitrary discs)
Suppose that for every arc e = (u,v) not in H and every node x:
`d_{H-F'}^U(u,v) <= t L_e`, where `F' = B(p(x), 2 rho) \ {u,v}`.
Then H is D_rho-robust.
**Proof.** Take F in D_rho avoiding u, v. If F is empty, use x = u: `H - F'` is a subgraph of H = H - F.
Otherwise pick x in F; all of F lies within 2 rho of p(x), so F is a subset of F' and
`d_{H-F}^U(u,v) <= d_{H-F'}^U(u,v) <= t L_e`. Apply D1. QED

The condition is sufficient, not necessary (it is conservative).

**Node-centred discs of radius rho are not enough.** Let rho = 1, u = (-10,0), v = (10,0),
x = (0,0.9), y = (0,-0.9), with paths u->x->v and u->y->v. No node-centred disc avoiding u, v removes
both x and y, but the disc centred at (0,0) does.

## Scope
* For hourly weights apply each statement hour by hour (snapshot model).
* `extensions/run_e6.py` certifies *node-centred* discs, base-to-site pairs and two hours. Its
  certificate does not by itself imply D_rho robustness; off-node discs are only sampled there.
* These are elementary arguments; no novelty is claimed. Related work has not been searched for this note.
* No size bound for robust spanners is given.
