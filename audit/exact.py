"""Exact minimum one-way t-spanner of a whole network by mixed-integer programming.

Arc f may be omitted only if, in every hour h, some path P of other retained arcs
has length_h(P) <= t w_h(f). By Theorem 1 this is equivalent to the spanner
property, so with all such paths enumerated the model is exact.
"""
import heapq
import math

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


class TooManyPaths(Exception):
    pass


def _to_target(radj, target, h, skip, limit):
    dist, heap = {target: 0.0}, [(0.0, target)]
    while heap:
        d, x = heapq.heappop(heap)
        if d > dist[x]:
            continue
        for y, e, w in radj[x]:
            nd = d + w[h]
            if e != skip and nd <= limit and nd < dist.get(y, math.inf):
                dist[y] = nd
                heapq.heappush(heap, (nd, y))
    return dist


def paths(adj, radj, u, v, h, skip, limit, cap):
    """All simple u->v paths (as arc sets) of length <= limit that avoid arc `skip`."""
    togo = _to_target(radj, v, h, skip, limit)
    found, stack = [], [(u, 0.0, (), {u})]
    while stack:
        x, length, used, seen = stack.pop()
        for y, e, w in adj[x]:
            nl = length + w[h]
            if e == skip or y in seen or nl + togo.get(y, math.inf) > limit:
                continue
            if y == v:
                found.append(frozenset(used + (e,)))
                if len(found) > cap:
                    raise TooManyPaths
            else:
                stack.append((y, nl, used + (e,), seen | {y}))
    return found


def minimum_spanner(n, tails, heads, W, t, time_limit=600, cap=3000):
    m = len(tails)
    adj, radj = [[] for _ in range(n)], [[] for _ in range(n)]
    for e, (u, v) in enumerate(zip(tails, heads)):
        w = W[e].tolist()
        adj[u].append((v, e, w))
        radj[v].append((u, e, w))
    need = {}
    for f in range(m):
        options = set()
        for h in range(W.shape[1]):
            limit = t * W[f, h] * (1 + 1e-9)
            options.add(frozenset(paths(adj, radj, tails[f], heads[f], h, f, limit, cap)))
        # A superset of another path set gives a weaker (redundant) constraint.
        need[f] = [a for a in options if not any(b < a for b in options)]
    forced = np.array([frozenset() in need[f] for f in range(m)])

    index, rows, cols, vals, lower, r = {}, [], [], [], [], 0

    def path_var(p):
        return index.setdefault(p, m + len(index))

    links = []
    for f in np.flatnonzero(~forced):
        for group in need[f]:
            # y_f + sum z_P >= 1
            for col in [int(f)] + [path_var(p) for p in group]:
                rows.append(r), cols.append(col), vals.append(1.0)
            lower.append(1.0)
            r += 1
    for p, z in index.items():
        links += [(z, e) for e in p if not forced[e]]
    for z, e in links:  # y_e - z_P >= 0
        rows += [r, r]
        cols += [e, z]
        vals += [1.0, -1.0]
        lower.append(0.0)
        r += 1

    size = m + len(index)
    cost = np.r_[np.ones(m), np.zeros(len(index))]
    integrality = np.r_[np.ones(m), np.zeros(len(index))]
    lb = np.r_[forced.astype(float), np.zeros(len(index))]
    constraints = []
    if r:
        A = sparse.csr_matrix((vals, (rows, cols)), shape=(r, size))
        constraints.append(LinearConstraint(A, np.array(lower), np.inf))
    res = milp(cost, constraints=constraints, integrality=integrality,
               bounds=Bounds(lb, np.ones(size)),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    keep = None if res.x is None else res.x[:m] > 0.5
    bound = getattr(res, "mip_dual_bound", None)
    if res.status == 0:
        bound = res.fun
    if bound is None:
        bound = float(forced.sum())
    return dict(keep=keep, optimal=res.status == 0,
                lower_bound=max(int(math.ceil(bound - 1e-6)), int(forced.sum())))
