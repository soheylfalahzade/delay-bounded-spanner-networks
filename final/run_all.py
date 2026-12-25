#!/usr/bin/env python3
"""Remaining experiments in one resumable, parallel run.

A. Lower bounds: an arc is forced if G minus that arc already violates the
   condition; every feasible spanner contains all forced arcs.
B. Any-hour round trips (outbound hour a, return hour b, all a, b):
       d_H^a(x,y) + d_H^b(y,x) <= t (d_G^a(x,y) + d_G^b(y,x)).
   With S(x,y) = max_h [d_H^h(x,y) - t d_G^h(x,y)] this holds for all a, b
   iff S(x,y) + S(y,x) <= 0, because the two maxima are independent.
C. Disc faults (radius rho) on top of the edge-wise certificate (Theorem D1):
   node-centred discs, the 2*rho cover of Theorem D5, and random off-node discs.
"""
from __future__ import annotations

import argparse
import glob
import heapq
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "extensions")]
from e7_lib import xy_of  # noqa: E402
from roundtrip import roundtrip_spanner as S  # noqa: E402

MODES = ("oneway", "roundtrip", "anyhour")


class State:
    """All-pairs distances of the current H, supporting reversible arc deletion."""

    def __init__(self, net, t, mode, keep=None):
        self.net, self.mode = net, mode
        self.keep = np.ones(net.m, bool) if keep is None else keep.copy()
        full = net.distances(np.ones(net.m, bool))
        self.bound = [t * d * (1 + S.RTOL) for d in full]
        self.mats, self.slot = net.matrices(self.keep)
        self.D = [dijkstra(C) for C in self.mats]
        if not self._ok(np.arange(net.n)):
            raise ValueError("start solution is infeasible")

    def _ok(self, rows):
        if rows.size == 0:
            return True
        D, B = self.D, self.bound
        if self.mode == "oneway":
            return all((d[rows] <= b[rows]).all() for d, b in zip(D, B))
        if self.mode == "roundtrip":
            return all((d[rows] + d[:, rows].T <= b[rows] + b[:, rows].T).all()
                       for d, b in zip(D, B))
        out = np.max([d[rows] - b[rows] for d, b in zip(D, B)], axis=0)
        back = np.max([d[:, rows] - b[:, rows] for d, b in zip(D, B)], axis=0)
        return bool((out + back.T <= 0).all())

    def _own_arc_fails(self, a, b, k):
        """Fast rejection on the pair (a, b); d(b, a) never uses arc a->b."""
        out = -math.inf
        for h, C in enumerate(self.mats):
            w = C.data[k]
            C.data[k] = np.inf
            d = dijkstra(C, indices=a)[b]
            C.data[k] = w
            out = max(out, d - self.bound[h][a, b])
            if self.mode == "oneway" and out > 0:
                return True
            if self.mode == "roundtrip" and (
                    d + self.D[h][b, a] > self.bound[h][a, b] + self.bound[h][b, a]):
                return True
        if self.mode != "anyhour":
            return False
        return out + max(D[b, a] - B[b, a] for D, B in zip(self.D, self.bound)) > 0

    def try_delete(self, e, commit=True):
        a, b, k = self.net.a[e], self.net.b[e], self.slot[e]
        if self._own_arc_fails(a, b, k):
            return False
        saved, changed = [], []
        for h, C in enumerate(self.mats):
            w = C.data[k]
            rows = np.flatnonzero(self.D[h][:, a] + w <= self.D[h][:, b] * (1 + S.RTOL))
            C.data[k] = np.inf
            old = self.D[h][rows].copy()
            if rows.size:
                self.D[h][rows] = dijkstra(C, indices=rows)
            saved.append((h, w, rows, old))
            changed.append(rows)
        ok = self._ok(np.unique(np.concatenate(changed)))
        if ok and commit:
            self.keep[e] = False
        else:
            for h, w, rows, old in saved:
                self.mats[h].data[k] = w
                self.D[h][rows] = old
        return ok


def reverse_delete(net, t, mode, start=None):
    state = State(net, t, mode, start)
    for e in np.argsort(-net.W.max(axis=1), kind="stable"):
        if state.keep[e]:
            state.try_delete(e)
    return state.keep


def forced(net, t, mode):
    state = State(net, t, mode)
    return np.array([not state.try_delete(e, commit=False) for e in range(net.m)])


# --- disc faults --------------------------------------------------------------
def detour(adj, u, v, h, budget, banned):
    """Internal nodes of a u->v path of length <= budget avoiding banned, or None."""
    dist, prev, heap = {u: 0.0}, {}, [(0.0, u)]
    while heap:
        d, x = heapq.heappop(heap)
        if x == v:
            path = set()
            while x != u:
                x = prev[x]
                path.add(x)
            return path - {u}
        if d > dist[x]:
            continue
        for y, w in adj[x]:
            nd = d + w[h]
            if y not in banned and nd <= budget and nd < dist.get(y, math.inf):
                dist[y], prev[y] = nd, x
                heapq.heappush(heap, (nd, y))
    return None


def disc_family(xy, centres, radius):
    return list({frozenset(np.flatnonzero(np.hypot(*(xy - c).T) <= radius).tolist())
                 for c in centres})


def index_faults(faults):
    at = {}
    for i, F in enumerate(faults):
        for x in F:
            at.setdefault(x, set()).add(i)
    return at


def broken_by(adj, u, v, weight, t, faults, at, exempt=False):
    """Indices of faults (avoiding u, v) under which arc (u,v) has no detour;
    -1 stands for the fault-free network. Stops at the first one found.
    exempt=True removes F minus {u, v} (Theorem D5); otherwise faults that
    contain u or v are skipped (Theorem D1)."""
    for h in range(len(weight)):
        budget = t * weight[h] * (1 + S.RTOL)
        first = detour(adj, u, v, h, budget, frozenset())
        if first is None:
            return -1
        witnesses = [first]
        for i in set().union(*(at.get(x, ()) for x in first)):
            F = faults[i]
            if exempt:
                F = F - {u, v}
            elif u in F or v in F:
                continue
            if any(not (p & F) for p in witnesses):
                continue
            path = detour(adj, u, v, h, budget, F)
            if path is None:
                return i
            witnesses.append(path)
    return None


def fault_greedy(net, t, faults, exempt=False):
    at = index_faults(faults)
    adj = [[] for _ in range(net.n)]
    keep = np.zeros(net.m, bool)
    for e in np.argsort(net.H.max(axis=1), kind="stable"):
        u, v = int(net.a[e]), int(net.b[e])
        if broken_by(adj, u, v, net.H[e].tolist(), t, faults, at, exempt) is not None:
            adj[u].append((v, net.H[e].tolist()))
            keep[e] = True
    return keep


def violated_discs(net, keep, t, faults):
    """Share of the given faults under which some removed arc loses its bound."""
    adj = [[] for _ in range(net.n)]
    for e in np.flatnonzero(keep):
        adj[int(net.a[e])].append((int(net.b[e]), net.H[e].tolist()))
    removed = [(int(net.a[e]), int(net.b[e]), net.H[e].tolist())
               for e in np.flatnonzero(~keep)]
    bad = 0
    for F in faults:
        at = index_faults([F])
        bad += any(u not in F and v not in F
                   and broken_by(adj, u, v, w, t, [F], at) is not None
                   for u, v, w in removed)
    return bad / len(faults)


# --- jobs ---------------------------------------------------------------------
def run_job(job):
    tag, source, t, rho, out, parts = job
    target = os.path.join(out, "jobs", f"{tag}_t{t}.json")
    if os.path.exists(target):
        return f"skip {tag} t={t}"
    clock = time.perf_counter()
    net = S.Network(S.load(source))
    rows = []

    def add(part, method, keep, **extra):
        rows.append(dict(network=tag, nodes=net.n, arcs=net.m, t=t, part=part,
                         method=method, kept_pct=100 * float(keep.mean()), **extra))

    one = reverse_delete(net, t, "oneway") if "spanner" in parts else None
    for mode in MODES if "spanner" in parts else ():
        keep = one if mode == "oneway" else reverse_delete(net, t, mode, one)
        low = forced(net, t, mode)
        assert not (low & ~keep).any()
        add("spanner", mode, keep, forced_pct=100 * float(low.mean()),
            worst_oneway=S.metrics(net, keep)["max_oneway"])

    xy = xy_of(net.G, list(net.G))
    rng = random.Random(0)
    offsets = [(rho * math.sqrt(rng.random()), 2 * math.pi * rng.random(),
                rng.randrange(net.n)) for _ in range(200)]
    random_discs = disc_family(
        xy, [xy[i] + (r * math.cos(a), r * math.sin(a)) for r, a, i in offsets], rho)
    families = (("no_fault", []), ("node_discs", disc_family(xy, xy, rho)),
                ("cover_2rho", disc_family(xy, xy, 2 * rho)))
    for name, faults in families if "disc" in parts else ():
        keep = fault_greedy(net, t, faults, exempt=name == "cover_2rho")
        violated = 100 * violated_discs(net, keep, t, random_discs)
        if name == "cover_2rho" and violated:
            raise AssertionError("Theorem D5 contradicted: implementation error")
        add("disc", name, keep, rho=rho, random_disc_violation_pct=violated)

    with open(target + ".tmp", "w") as fh:
        json.dump(rows, fh)
    os.replace(target + ".tmp", target)
    return f"done {tag} t={t} ({time.perf_counter() - clock:.0f} s)"


def discover(cache, max_nodes):
    """One cached graph per (city, size), smallest first."""
    found = {}
    for path in sorted(glob.glob(os.path.join(cache, "*.pkl"))):
        city = os.path.basename(path).rsplit("_", 1)[0]
        try:
            net = S.Network(S.load(path))
        except Exception as exc:  # report and continue with the other graphs
            print(f"cannot use {path}: {exc}")
            continue
        if net.n <= max_nodes:
            found[(city, net.n, net.m)] = (f"{city}_{net.n}", path)
    return [found[k] for k in sorted(found, key=lambda k: k[1])]


def report(out):
    rows = [r for f in sorted(glob.glob(os.path.join(out, "jobs", "*.json")))
            for r in json.load(open(f))]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "all_results.csv"), index=False)
    text = []
    for part, cols in (("spanner", ["kept_pct", "forced_pct", "worst_oneway"]),
                       ("disc", ["kept_pct", "random_disc_violation_pct"])):
        if part not in set(df.part):
            continue
        table = df[df.part == part].groupby(["t", "method"])[cols].median().round(2)
        text.append(f"## {part}: median over {df.network.nunique()} networks\n"
                    f"```\n{table.to_string()}\n```\n")
    with open(os.path.join(out, "REPORT.md"), "w") as fh:
        fh.write("\n".join(text))
    print("\n".join(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default=os.path.expanduser("~/repo/results/graph_cache"))
    ap.add_argument("--sources", nargs="+", help="override, e.g. synthetic:Yazd metrla")
    ap.add_argument("--max-nodes", type=int, default=900)
    ap.add_argument("--t", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--rho", type=float, default=150.0, help="disc radius, metres")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "final"))
    ap.add_argument("--parts", nargs="+", default=["spanner", "disc"],
                    choices=["spanner", "disc"])
    args = ap.parse_args()
    graphs = ([(s.replace(":", "_"), s) for s in args.sources] if args.sources
              else discover(args.cache, args.max_nodes))
    if not graphs:
        ap.error(f"no usable graph found in {args.cache}")
    os.makedirs(os.path.join(args.out, "jobs"), exist_ok=True)
    jobs = [(tag, src, t, args.rho, args.out, args.parts) for tag, src in graphs for t in args.t]
    print(f"{len(graphs)} networks, {len(jobs)} jobs, {args.workers} workers", flush=True)
    with Pool(args.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)
    report(args.out)


if __name__ == "__main__":
    main()
