"""Robust delay-bounded spanner under interval travel times.

Edges carry lo[tau] <= realised travel time <= hi[tau]. Certificate:
    for every arc e=(u,v) not in H and hour tau:
        dist_H(u, v, tau; hi) <= t * lo(e, tau)
Then for ANY realisation w in [lo, hi]: dist_H(w) <= dist_H(hi) <= t*lo(e) <= t*w(e),
so the all-pairs bound holds by the same triangle-inequality argument as Theorem 1.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import networkx as nx
import run_spanner_benchmark as R

EPS = 1e-9


def robust_greedy(G, t, lo_attr="lo", hi_attr="hi", hours=None):
    hours = list(R.HOURS) if hours is None else list(hours)
    edges = sorted(G.edges(data=True), key=lambda e: max(e[2][hi_attr]))
    adj = {n: {} for n in G.nodes()}
    kept = []
    for u, v, d in edges:
        lo, hi = d[lo_attr], d[hi_attr]
        add = False
        for tau in sorted(hours, key=lambda x: lo[x]):
            budget = t * lo[tau]
            if R.bounded_dijkstra(adj, u, v, tau, budget) > budget + EPS:
                add = True
                break
        if add:
            adj[u][v] = hi
            kept.append((u, v))
    return kept


def point_greedy(G, t, attr, hours=None):
    """Nominal greedy on a single cost vector per arc (same code as the repo)."""
    hours = list(R.HOURS) if hours is None else list(hours)
    edges = sorted(G.edges(data=True), key=lambda e: max(e[2][attr]))
    adj = {n: {} for n in G.nodes()}
    kept = []
    for u, v, d in edges:
        c = d[attr]
        add = False
        for tau in sorted(hours, key=lambda x: c[x]):
            budget = t * c[tau]
            if R.bounded_dijkstra(adj, u, v, tau, budget) > budget + EPS:
                add = True
                break
        if add:
            adj[u][v] = c
            kept.append((u, v))
    return kept


def violation_stats(G, kept, t, realised_attr_list, hours=None):
    """For each realisation (dict arc -> 24-vector): share of arcs that violate
    the bound on that realisation, and whether the whole certificate holds."""
    hours = list(R.HOURS) if hours is None else list(hours)
    kept_set = set(kept)
    out = []
    for real in realised_attr_list:
        adj = {n: {} for n in G.nodes()}
        for (u, v) in kept:
            adj[u][v] = real[(u, v)]
        viol = 0
        total = 0
        for (u, v) in G.edges():
            if (u, v) in kept_set:
                continue
            total += 1
            bad = False
            for tau in hours:
                budget = t * real[(u, v)][tau]
                if R.bounded_dijkstra(adj, u, v, tau, budget) > budget + EPS:
                    bad = True
                    break
            viol += bad
        out.append((viol, total))
    return out
