"""Shared helpers for disc-cut analyses (import-safe)."""
import math
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree


def xy_of(G, nodes):
    return np.array([[G.nodes[x]["x"] * 111000 * math.cos(math.radians(G.nodes[x]["y"])), G.nodes[x]["y"] * 111000] for x in nodes])


def _csr(row, col, n, inside):
    keep = ~(inside[row] | inside[col])
    return sp.csr_matrix((np.ones(int(keep.sum()), dtype=np.int8), (row[keep], col[keep])), shape=(n, n))


def reaches(row, col, n, inside, s, t):
    order = breadth_first_order(_csr(row, col, n, inside), s, directed=True, return_predecessors=False)
    return t in set(order.tolist())


def reach_sizes(row, col, n, inside, s, t):
    A = _csr(row, col, n, inside)
    f = len(breadth_first_order(A, s, directed=True, return_predecessors=False))
    b = len(breadth_first_order(A.T.tocsr(), t, directed=True, return_predecessors=False))
    return f, b


def disc_min(xy, tree, row, col, n, path_nodes, s, t, cap, acc):
    """(radius, centre index) of the smallest node-centred disc (<= cap) that disconnects s->t while staying
    >= acc metres away from s and t; (inf, None) if none."""
    cands = set()
    for lst in tree.query_ball_point(xy[path_nodes], cap):
        cands.update(lst)
    best, bc = cap + 1e-6, None
    for c in cands:
        d = np.hypot(xy[:, 0] - xy[c, 0], xy[:, 1] - xy[c, 1])
        hi = min(best, min(d[s], d[t]) - acc)
        mask_hi = d < hi
        if not mask_hi.any() or reaches(row, col, n, mask_hi, s, t):
            continue
        ds = np.unique(d[mask_hi]); lo_i, hi_i = 0, len(ds) - 1
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if reaches(row, col, n, d <= ds[mid], s, t):
                lo_i = mid + 1
            else:
                hi_i = mid
        if ds[hi_i] < best:
            best, bc = float(ds[hi_i]), c
    return (best, bc) if bc is not None else (math.inf, None)


def core_snap(G, endpoints, max_m=400.0):
    U = nx.Graph(G.to_undirected(as_view=False))
    core = max(nx.biconnected_components(U), key=len)
    cn = [x for x in G.nodes() if x in core]
    tr = cKDTree(xy_of(G, cn))
    out, moved, dropped = [], 0, 0
    for x in endpoints:
        if x in core:
            out.append(x); continue
        d, i = tr.query(xy_of(G, [x])[0])
        if d <= max_m:
            out.append(cn[i]); moved += 1
        else:
            dropped += 1
    return list(dict.fromkeys(out)), moved, dropped
