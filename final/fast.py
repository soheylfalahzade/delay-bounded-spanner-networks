#!/usr/bin/env python3
"""Near-linear (empirically) one-way reverse deletion with local witnesses.

By Theorem D1 only omitted arcs need a detour of length <= t w. Deleting arc e can
break only e itself and omitted arcs whose stored detour uses e, so only those are
searched again, by Dijkstra bounded by t w. No all-pairs matrix is built. The
accept/reject rule, and therefore the output, equals that of the exact engine.

This does not apply to the round-trip condition, which has no arc-wise certificate.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from final import run_all as F  # noqa: E402
from final import segment_faults as SF  # noqa: E402
from roundtrip import roundtrip_spanner as S  # noqa: E402


def oneway_local(net, t):
    """Inclusion-minimal one-way t-spanner, longest arcs deleted first."""
    weights = net.H.tolist()
    tail, head = net.a.tolist(), net.b.tolist()
    adj = [[] for _ in range(net.n)]
    for e in range(net.m):
        adj[tail[e]].append((head[e], weights[e], e))
    keep = np.ones(net.m, bool)
    removed, used, stored = set(), {}, {}   # used: arc -> {(omitted arc, hour)}
    for e in np.argsort(-net.W.max(axis=1), kind="stable").tolist():
        removed.add(e)
        todo = [(e, h) for h in range(net.H.shape[1])] + list(used.get(e, ()))
        fresh = {}
        for f, h in todo:
            budget = t * weights[f][h] * (1 + S.RTOL)
            path = SF.detour(adj, tail[f], head[f], h, budget, removed)
            if path is None:
                removed.discard(e)
                break
            fresh[f, h] = path
        else:
            keep[e] = False
            for key, path in fresh.items():
                for arc in stored.get(key, ()):
                    used[arc].discard(key)
                stored[key] = path
                for arc in path:
                    used.setdefault(arc, set()).add(key)
    return keep


def compare_job(job):
    """Run the dense engine and count arcs that differ from the local engine."""
    tag, source, t = job
    net = S.Network(S.load(source))
    keep = oneway_local(net, t)
    clock = time.perf_counter()
    old = F.reverse_delete(net, t, "oneway")
    return tag, time.perf_counter() - clock, int((old != keep).sum())


def main():
    ap = argparse.ArgumentParser(description="Timing, and equality check where affordable.")
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--check-max-nodes", type=int, default=1500,
                    help="also run the dense engine up to this size and compare")
    ap.add_argument("--workers", type=int, default=12, help="for the dense comparison")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "speedup.csv"))
    args = ap.parse_args()
    if args.sources:
        graphs = [(s.replace(":", "_"), s) for s in args.sources]
    else:
        graphs = []
        for cache, limit in (("cache_osm", 900), ("cache_osm_large", 1500),
                             ("cache_osm_xl", 10 ** 7)):
            graphs += F.discover(os.path.join(ROOT, cache), limit)

    rows, jobs = [], []
    for tag, source in graphs:  # sequential: timings of the new engine are not contended
        net = S.Network(S.load(source))
        clock = time.perf_counter()
        keep = oneway_local(net, args.t)
        rows.append(dict(network=tag, nodes=net.n, arcs=net.m,
                         kept_pct=100 * float(keep.mean()),
                         new_s=time.perf_counter() - clock))
        print(f"timed {tag}: {net.m} arcs, {rows[-1]['new_s']:.2f} s", flush=True)
        if net.n <= args.check_max_nodes:
            jobs.append((tag, source, args.t))
    df = pd.DataFrame(rows).set_index("network")
    df.to_csv(args.out)

    with Pool(args.workers) as pool:  # largest first for a balanced load
        jobs.sort(key=lambda j: -df.arcs[j[0]])
        for i, (tag, seconds, differing) in enumerate(
                pool.imap_unordered(compare_job, jobs), 1):
            df.loc[tag, "old_s_parallel"] = seconds
            df.loc[tag, "arcs_differing"] = differing
            df.to_csv(args.out)
            print(f"[{i}/{len(jobs)}] checked {tag}: {differing} differing", flush=True)

    if df.arcs.nunique() >= 3:
        slope = np.polyfit(np.log(df.arcs), np.log(df.new_s), 1)[0]
        print(f"new engine: empirical exponent {slope:.2f} "
              f"({len(df)} networks, {df.arcs.min()}-{df.arcs.max()} arcs)")
    if jobs:
        print(f"networks checked: {len(jobs)}, arcs differing: {int(df.arcs_differing.sum())}")


if __name__ == "__main__":
    main()
