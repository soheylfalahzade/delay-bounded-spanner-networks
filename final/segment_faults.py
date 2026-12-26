#!/usr/bin/env python3
"""Segment-intersection disc faults: an arc fails if its straight segment meets the disc.

Theorem D1 carries over: every arc of a surviving path of G survives, so H is
robust iff every omitted arc e that survives fault F has a detour of length
<= t w_e in H - F, in every hour. (Arcs are drawn as straight chords between
their end nodes; real street curvature is not modelled.)
"""
from __future__ import annotations

import argparse
import heapq
import math
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "extensions")]
from e7_lib import xy_of  # noqa: E402
from final import run_all as F  # noqa: E402


def segment_family(p, q, centres, radius):
    """Distinct sets of arcs whose segment [p_e, q_e] meets a disc."""
    d = q - p
    length2 = np.maximum((d * d).sum(axis=1), 1e-12)
    out = set()
    for c in centres:
        s = np.clip(((c - p) * d).sum(axis=1) / length2, 0.0, 1.0)
        near = p + s[:, None] * d - c
        out.add(frozenset(np.flatnonzero(np.hypot(*near.T) <= radius).tolist()))
    out.discard(frozenset())
    return list(out)


def detour(adj, u, v, h, budget, failed):
    """Arc ids of a u->v path of length <= budget avoiding `failed`, or None."""
    dist, prev, heap = {u: 0.0}, {}, [(0.0, u)]
    while heap:
        d, x = heapq.heappop(heap)
        if x == v:
            used = set()
            while x != u:
                x, e = prev[x]
                used.add(e)
            return used
        if d > dist[x]:
            continue
        for y, w, e in adj[x]:
            nd = d + w[h]
            if e not in failed and nd <= budget and nd < dist.get(y, math.inf):
                dist[y], prev[y] = nd, (x, e)
                heapq.heappush(heap, (nd, y))
    return None


def has_violation(adj, e, u, v, weight, t, faults, at):
    for h in range(len(weight)):
        budget = t * weight[h] * (1 + F.S.RTOL)
        first = detour(adj, u, v, h, budget, frozenset())
        if first is None:
            return True
        witnesses = [first]
        for i in set().union(*(at.get(a, ()) for a in first)):
            failed = faults[i]
            if e in failed or any(not (w & failed) for w in witnesses):
                continue
            path = detour(adj, u, v, h, budget, failed)
            if path is None:
                return True
            witnesses.append(path)
    return False


def greedy(net, t, faults):
    at = F.index_faults(faults)
    adj = [[] for _ in range(net.n)]
    keep = np.zeros(net.m, bool)
    for e in np.argsort(net.H.max(axis=1), kind="stable"):
        u, v, w = int(net.a[e]), int(net.b[e]), net.H[e].tolist()
        if has_violation(adj, int(e), u, v, w, t, faults, at):
            adj[u].append((v, w, int(e)))
            keep[e] = True
    return keep


def violating_share(net, keep, t, faults):
    """Share of faults under which some surviving omitted arc loses its bound."""
    adj = [[] for _ in range(net.n)]
    for e in np.flatnonzero(keep):
        adj[int(net.a[e])].append((int(net.b[e]), net.H[e].tolist(), int(e)))
    omitted = [(int(e), int(net.a[e]), int(net.b[e]), net.H[e].tolist())
               for e in np.flatnonzero(~keep)]
    bad = 0
    for failed in faults:
        at = F.index_faults([failed])
        bad += any(e not in failed and has_violation(adj, e, u, v, w, t, [failed], at)
                   for e, u, v, w in omitted)
    return bad / len(faults) if faults else float("nan")


def run_job(job):
    tag, source, t, rho = job
    net = F.S.Network(F.S.load(source))
    xy = xy_of(net.G, list(net.G))
    p, q = xy[net.a], xy[net.b]
    rng = random.Random(0)
    centres = []
    for _ in range(200):  # off-node test discs
        r, angle = rho * math.sqrt(rng.random()), 2 * math.pi * rng.random()
        centres.append(xy[rng.randrange(net.n)] + (r * math.cos(angle), r * math.sin(angle)))
    test = segment_family(p, q, centres, rho)
    designs = {
        "no_fault": lambda: F.fault_greedy(net, t, []),
        "node_model": lambda: F.fault_greedy(net, t, F.disc_family(xy, xy, rho)),
        "segment_model": lambda: greedy(net, t, segment_family(p, q, xy, rho)),
    }
    rows = []
    for name, build in designs.items():
        keep = build()
        rows.append(dict(network=tag, nodes=net.n, t=t, rho=rho, design=name,
                         kept_pct=100 * float(keep.mean()),
                         violation_pct=100 * violating_share(net, keep, t, test)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache_osm"))
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--t", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--rho", type=float, default=150.0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "segment_faults"))
    args = ap.parse_args()
    graphs = ([(s.replace(":", "_"), s) for s in args.sources] if args.sources
              else F.discover(args.cache, 900))
    if not graphs:
        ap.error(f"no usable graph in {args.cache}")
    os.makedirs(args.out, exist_ok=True)
    jobs = [(tag, src, t, args.rho) for tag, src in graphs for t in args.t]
    rows = []
    with Pool(args.workers) as pool:
        for i, new in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows += new
            pd.DataFrame(rows).to_csv(os.path.join(args.out, f"rho{args.rho:g}.csv"), index=False)
            print(f"[{i}/{len(jobs)}] {new[0]['network']} t={new[0]['t']}", flush=True)
    print(pd.DataFrame(rows).groupby(["t", "design"])[["kept_pct", "violation_pct"]]
          .median().round(2).to_string())


if __name__ == "__main__":
    main()
