"""E1c: protect base -> TARGET-SET paths (not every node). Targets = random sample
(stand-in for hospitals / incident hot-spots, which we do not have)."""
import sys, os, json, heapq, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import networkx as nx
import run_spanner_benchmark as R
from terminal_spanner import sp_tree, farthest_point_bases, _relax_from, INF, EPS

SYN = os.environ.get("SYNTHETIC", "0") == "1"


def target_spanner(G, bases, targets, t, attr="tt"):
    Hadj = {n: {} for n in G.nodes()}
    kept = set()
    for tau in R.HOURS:
        for b in bases:
            dG, pred = sp_tree(G, b, tau, attr)
            dH = {b: 0.0}
            pq = [(0.0, b)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dH.get(u, INF) + EPS:
                    continue
                for v, w in Hadj[u].items():
                    nd = d + w[tau]
                    if nd + EPS < dH.get(v, INF):
                        dH[v] = nd
                        heapq.heappush(pq, (nd, v))
            for v in sorted((x for x in targets if x in dG), key=dG.get):
                if v == b or dH.get(v, INF) <= t * dG[v] + EPS:
                    continue
                x = v
                path = []
                while x != b:                       # walk the tree path back to base
                    path.append((pred[x], x)); x = pred[x]
                for (p, c) in reversed(path):
                    if (p, c) not in kept:
                        kept.add((p, c)); Hadj[p][c] = G[p][c][attr]
                    nd = dH.get(p, INF) + G[p][c][attr][tau]
                    if nd + EPS < dH.get(c, INF):
                        dH[c] = nd
                        _relax_from(Hadj, dH, c, tau)
    return kept, Hadj


def verify(G, kept, bases, targets, t, attr="tt"):
    H = nx.DiGraph(); H.add_nodes_from(G.nodes())
    for u, v in kept:
        H.add_edge(u, v, **G[u][v])
    viol = 0
    for tau in R.HOURS:
        for b in bases:
            w = lambda u, v, d: d[attr][tau]
            dG = nx.single_source_dijkstra_path_length(G, b, weight=w)
            dH = nx.single_source_dijkstra_path_length(H, b, weight=w)
            for v in targets:
                if v != b and v in dG and dG[v] > 0 and dH.get(v, INF) > t * dG[v] * (1 + 1e-9):
                    viol += 1
    return viol


