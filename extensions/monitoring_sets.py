"""Distance-based arc monitoring on a backbone.

A pair (x, y) of monitor nodes 'monitors' every arc on the (unique, generic
weights) free-flow shortest x->y path inside the backbone: if such an arc is
closed, the measured x->y travel time changes. A monitor set M is complete
if every monitorable arc is monitored by some ordered pair in M.
Compared with the classic incident-arc ('camera at intersection') cover.
"""
import heapq
import networkx as nx

INF = float("inf")


def arc_index(H):
    arcs = list(H.edges())
    return arcs, {a: i for i, a in enumerate(arcs)}


def pair_masks(H, attr="free_flow"):
    arcs, idx = arc_index(H)
    nodes = list(H.nodes())
    mask = {}
    for s in nodes:
        dist, pred, seen, pq, c = {}, {}, {s: 0.0}, [(0.0, 0, s)], 1
        while pq:
            d, _, u = heapq.heappop(pq)
            if u in dist:
                continue
            dist[u] = d
            for v, data in H[u].items():
                nd = d + data[attr]
                if nd < seen.get(v, INF) - 1e-12:
                    seen[v] = nd
                    pred[v] = u
                    heapq.heappush(pq, (nd, c, v))
                    c += 1
        m = {s: 0}
        for v in sorted(dist, key=dist.get):
            if v == s:
                continue
            p = pred[v]
            m[v] = m[p] | (1 << idx[(p, v)])
        mask[s] = m
    return arcs, mask


def greedy_monitor_set(H, attr="free_flow"):
    arcs, mask = pair_masks(H, attr)
    full = (1 << len(arcs)) - 1
    coverable = 0
    for s in mask:
        for v, m in mask[s].items():
            coverable |= m
    nodes = list(H.nodes())
    M, covered = [], 0
    # seed with the best ordered pair (single vertices have zero gain at start)
    bx = by = None; bg = -1
    for x in nodes:
        for y, m in mask[x].items():
            g = bin(m).count("1")
            if g > bg:
                bx, by, bg = x, y, g
    if bg > 0:
        M = [bx, by]
        covered = mask[bx][by] | mask[by].get(bx, 0)
    while covered != coverable:
        best, best_gain, best_cov = None, -1, None
        for v in nodes:
            if v in M:
                continue
            cov = covered
            for x in M:
                cov |= mask[x].get(v, 0) | mask[v].get(x, 0)
            gain = bin(cov & ~covered).count("1")
            if gain > best_gain:
                best, best_gain, best_cov = v, gain, cov
        if best_gain <= 0:
            # remaining arcs need a pair outside M: add the best new ordered pair
            bp, bgain = None, 0
            for x in nodes:
                for y, m in mask[x].items():
                    if (x not in M or y not in M) and bin(m & ~covered).count("1") > bgain:
                        bp, bgain = (x, y), bin(m & ~covered).count("1")
            if bp is None:
                break
            for z in bp:
                if z not in M:
                    M.append(z)
            covered |= mask[bp[0]][bp[1]]
            continue
        M.append(best)
        covered = best_cov
        if len(M) > len(nodes):
            break
    return {"monitors": M, "n_arcs": len(arcs),
            "coverable_arcs": bin(coverable).count("1"),
            "covered": bin(covered).count("1")}


def incident_cover(H):
    """Greedy: every arc has a monitored endpoint (camera at the intersection)."""
    left = set(H.edges())
    M = []
    while left:
        cnt = {}
        for u, v in left:
            cnt[u] = cnt.get(u, 0) + 1
            cnt[v] = cnt.get(v, 0) + 1
        w = max(cnt, key=cnt.get)
        M.append(w)
        left = {(u, v) for (u, v) in left if u != w and v != w}
    return M
