"""Independent certificate checker.

Deliberately shares no code with the construction engines: its own Dijkstra,
all pairs, all hours, on the arc set that was actually produced.
"""
import heapq

import numpy as np


def all_pairs(n, arcs):
    """arcs: iterable of (tail, head, weight). Returns an n x n distance matrix."""
    adj = [[] for _ in range(n)]
    for u, v, w in arcs:
        adj[u].append((v, w))
    out = np.full((n, n), np.inf)
    for s in range(n):
        dist = [np.inf] * n
        dist[s], heap = 0.0, [(0.0, s)]
        while heap:
            d, x = heapq.heappop(heap)
            if d > dist[x]:
                continue
            for y, w in adj[x]:
                if d + w < dist[y]:
                    dist[y] = d + w
                    heapq.heappush(heap, (d + w, y))
        out[s] = dist
    return out


def violations(n, tails, heads, W, keep, t, mode, rtol=1e-8):
    """Number of ordered pairs breaking the guarantee. W has shape (|E|, hours)."""
    bad = np.zeros((n, n), bool)
    slack = np.full((n, n), -np.inf)
    for h in range(W.shape[1]):
        G = all_pairs(n, zip(tails, heads, W[:, h].tolist()))
        H = all_pairs(n, ((tails[e], heads[e], float(W[e, h])) for e in np.flatnonzero(keep)))
        limit = t * G * (1 + rtol)
        if mode == "oneway":
            bad |= H > limit
        elif mode == "roundtrip":
            bad |= H + H.T > limit + limit.T
        elif mode == "anyhour":
            slack = np.maximum(slack, H - limit)
        else:
            raise ValueError(mode)
    if mode == "anyhour":
        bad = slack + slack.T > 0
    np.fill_diagonal(bad, False)
    return int(bad.sum())
