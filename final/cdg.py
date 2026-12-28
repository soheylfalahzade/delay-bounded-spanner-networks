#!/usr/bin/env python3
"""Baseline: the (2k-1) round-trip spanner of Cen, Duan and Gu (ICALP 2020,
arXiv:1911.12411), Section 3, for k = 2 (stretch 3).

For k = 2 Lemma 8 forces h = 1 in Cover, so each iteration takes the vertex u of
largest R(u) among the remaining set U, adds in- and out-trees of the ball of
radius min(R(u), L) in G[U] and removes u. The processing order does not depend
on L and Dijkstra trees of smaller radii are prefixes of larger ones, so the
union over all length scales equals one pass with radius R(u).
The hitting set is built greedily (deterministic set cover).
"""
from __future__ import annotations

import argparse
import heapq
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from final import fast, run_all as F  # noqa: E402
from roundtrip import roundtrip_spanner as S  # noqa: E402


def ball_tree(adj, source, allowed, radius):
    """Distances and parent arcs of all allowed vertices closer than radius."""
    dist, parent, done, heap = {source: 0.0}, {}, {}, [(0.0, source)]
    while heap:
        d, x = heapq.heappop(heap)
        if x in done:
            continue
        done[x] = d
        for y, w, e in adj[x]:
            nd = d + w
            if allowed[y] and nd < radius and nd < dist.get(y, math.inf):
                dist[y], parent[y] = nd, e
                heapq.heappush(heap, (nd, y))
    return done, parent


def cdg_hour(net, h):
    """Arc mask of the stretch-3 round-trip spanner for the weights of hour h."""
    n = net.n
    C = net.matrices(np.ones(net.m, bool))[0][h]
    D = dijkstra(C)
    rt = D + D.T
    p = max(1, math.ceil(n ** 0.5))
    R = np.sort(rt, axis=1)[:, p - 1]  # open ball of radius R(u) has < p <= ceil(sqrt n) nodes
    keep = np.zeros(net.m, bool)

    # E0: trees of a hitting set of the closed balls.
    member = rt <= R[:, None] * (1 + S.RTOL)
    uncovered, hubs = np.ones(n, bool), []
    while uncovered.any():
        hub = int(np.argmax(member[uncovered].sum(axis=0)))
        hubs.append(hub)
        uncovered &= ~member[:, hub]

    out = [[] for _ in range(n)]
    back = [[] for _ in range(n)]
    for e in range(net.m):
        u, v, w = int(net.a[e]), int(net.b[e]), float(net.H[e, h])
        out[u].append((v, w, e))
        back[v].append((u, w, e))
    everyone = [True] * n
    for hub in hubs:
        for adj in (out, back):
            keep[list(ball_tree(adj, hub, everyone, math.inf)[1].values())] = True

    # Cover with h = 1.
    allowed = [True] * n
    for u in np.argsort(-R, kind="stable").tolist():
        if R[u] > 0:
            forward, fp = ball_tree(out, u, allowed, R[u])
            backward, bp = ball_tree(back, u, allowed, R[u])
            for v in forward.keys() & backward.keys():
                if v != u and forward[v] + backward[v] < R[u]:
                    for parent, previous in ((fp, net.a), (bp, net.b)):
                        x = v
                        while x != u:
                            keep[parent[x]] = True
                            x = int(previous[parent[x]])
        allowed[u] = False
    return keep


def run_job(job):
    tag, source = job
    net = S.Network(S.load(source))
    peak = int(np.argmax(net.H.mean(axis=0)))
    single = S.Network(net.G)
    single.H = single.H[:, [peak]]
    single.W = single.H
    union = np.zeros(net.m, bool)
    for h in range(net.H.shape[1]):
        union |= cdg_hour(net, h)
    ours_peak = F.reverse_delete(single, 3.0, "roundtrip", fast.oneway_local(single, 3.0))
    ours_all = F.reverse_delete(net, 3.0, "roundtrip", fast.oneway_local(net, 3.0))
    rows = []
    for scope, network, method, keep in (
            ("peak_hour", single, "cen_duan_gu", cdg_hour(single, 0)),
            ("peak_hour", single, "reverse_delete", ours_peak),
            ("all_hours", net, "cen_duan_gu", union),
            ("all_hours", net, "reverse_delete", ours_all)):
        m = S.metrics(network, keep)
        rows.append(dict(network=tag, nodes=net.n, arcs=net.m, scope=scope, method=method,
                         kept_pct=m["kept_pct"], max_roundtrip=m["max_roundtrip"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Stretch-3 round-trip baseline comparison.")
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cdg_baseline.csv"))
    args = ap.parse_args()
    graphs = ([(s.replace(":", "_"), s) for s in args.sources] if args.sources else
              F.discover(os.path.join(ROOT, "cache_osm"), 900)
              + F.discover(os.path.join(ROOT, "cache_osm_large"), 1500))
    rows = []
    if os.path.exists(args.out):  # resume: skip networks already finished
        rows = pd.read_csv(args.out).to_dict("records")
    done = {r["network"] for r in rows}
    todo = [g for g in graphs if g[0] not in done]
    if not args.sources:          # largest first balances the workers
        todo.sort(key=lambda g: -int(g[0].rsplit("_", 1)[1]))
    print(f"{len(done)} done, {len(todo)} to run, {args.workers} workers", flush=True)
    with Pool(args.workers) as pool:
        for i, new in enumerate(pool.imap_unordered(run_job, todo), 1):
            rows += new
            pd.DataFrame(rows).to_csv(args.out + ".tmp", index=False)
            os.replace(args.out + ".tmp", args.out)
            print(f"[{i}/{len(todo)}] {new[0]['network']}", flush=True)
    df = pd.DataFrame(rows)
    print(df.groupby(["scope", "method"])[["kept_pct", "max_roundtrip"]]
          .agg(["median", "max"]).round(3).to_string())
    assert (df.max_roundtrip <= 3 * (1 + 1e-8)).all(), "stretch guarantee violated"


if __name__ == "__main__":
    main()
