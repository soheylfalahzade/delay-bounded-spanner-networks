"""Terminal (source-wise) delay-bounded spanner.

Guarantee (certified by construction, re-checked independently):
    for every base b in B, every node v, every hour tau:
        dist_H(b, v, tau) <= t * dist_G(b, v, tau)

Only paths that start at a response base are protected, instead of all
node pairs. Construction: for each (base, hour) walk the shortest-path tree
of G in order of distance; if v already satisfies the bound in H, skip it,
otherwise add its tree-parent arc. The parent was processed earlier, so the
bound holds for it, and adding the arc gives dist_H(b,v) <= t*d(b,p)+w <=
t*d(b,v) because t >= 1.
"""
import heapq
import sys
import os

import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import run_spanner_benchmark as R  # noqa: E402

INF = float("inf")
EPS = 1e-9


def sp_tree(G, b, tau, attr="tt"):
    dist, pred, seen, pq, c = {}, {}, {b: 0.0}, [(0.0, 0, b)], 1
    while pq:
        d, _, u = heapq.heappop(pq)
        if u in dist:
            continue
        dist[u] = d
        for v, data in G[u].items():
            nd = d + data[attr][tau]
            if nd + EPS < seen.get(v, INF):
                seen[v] = nd
                pred[v] = u
                heapq.heappush(pq, (nd, c, v))
                c += 1
    return dist, pred


def _relax_from(Hadj, dH, start, tau):
    """Propagate improved distances after adding an arc into `start`."""
    pq = [(dH[start], start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dH.get(u, INF) + EPS:
            continue
        for v, w in Hadj[u].items():
            nd = d + w[tau]
            if nd + EPS < dH.get(v, INF):
                dH[v] = nd
                heapq.heappush(pq, (nd, v))


def terminal_spanner(G, bases, t, hours=None, attr="tt"):
    hours = list(R.HOURS) if hours is None else list(hours)
    Hadj = {n: {} for n in G.nodes()}
    kept = set()
    for tau in hours:
        for b in bases:
            dG, pred = sp_tree(G, b, tau, attr)
            dH = {b: 0.0}
            # distances in current H (monotone: H only grows)
            tmp = [(0.0, b)]
            while tmp:
                d, u = heapq.heappop(tmp)
                if d > dH.get(u, INF) + EPS:
                    continue
                for v, w in Hadj[u].items():
                    nd = d + w[tau]
                    if nd + EPS < dH.get(v, INF):
                        dH[v] = nd
                        heapq.heappush(tmp, (nd, v))
            for v in sorted(dG, key=dG.get):
                if v == b:
                    continue
                if dH.get(v, INF) <= t * dG[v] + EPS:
                    continue
                p = pred[v]
                if (p, v) not in kept:
                    kept.add((p, v))
                    Hadj[p][v] = G[p][v][attr]
                # dH[p] satisfies the bound (processed earlier)
                nd = dH.get(p, INF) + G[p][v][attr][tau]
                if nd + EPS < dH.get(v, INF):
                    dH[v] = nd
                    _relax_from(Hadj, dH, v, tau)
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    for u, v in kept:
        H.add_edge(u, v, **G[u][v])
    H.graph.update(G.graph)
    return H


def verify_terminal(G, H, bases, t, hours=None, attr="tt"):
    """Independent check: full Dijkstra on G and on H (different code path)."""
    hours = list(R.HOURS) if hours is None else list(hours)
    worst, viol = 1.0, 0
    for tau in hours:
        for b in bases:
            dG = nx.single_source_dijkstra_path_length(
                G, b, weight=lambda u, v, d: d[attr][tau])
            dH = nx.single_source_dijkstra_path_length(
                H, b, weight=lambda u, v, d: d[attr][tau])
            for v, g in dG.items():
                if v == b or g <= 0:
                    continue
                h = dH.get(v, INF)
                worst = max(worst, h / g)
                if h > t * g * (1 + 1e-9):
                    viol += 1
    return {"worst_ratio": worst, "violations": viol}


def farthest_point_bases(G, k, seed_node=None):
    """Farthest-point sampling on free-flow time (as in section 5p)."""
    nodes = list(G.nodes())
    first = seed_node if seed_node is not None else nodes[0]
    bases = [first]
    dmin = nx.single_source_dijkstra_path_length(G, first, weight="free_flow")
    while len(bases) < k:
        nxt = max((n for n in nodes if n in dmin), key=lambda n: dmin[n])
        bases.append(nxt)
        d2 = nx.single_source_dijkstra_path_length(G, nxt, weight="free_flow")
        for n in list(dmin):
            dmin[n] = min(dmin[n], d2.get(n, INF))
    return bases
