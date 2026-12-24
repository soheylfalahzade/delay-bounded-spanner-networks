#!/usr/bin/env python3
"""Inclusion-minimal one-way and round-trip t-spanners by exact reverse deletion.

One-way : d_H(x,y)            <= t * d_G(x,y)             for all x, y, hours
Round   : d_H(x,y) + d_H(y,x) <= t * (d_G(x,y)+d_G(y,x))  for all x, y, hours

Every deletion is accepted only if the all-pairs condition still holds. All runs
use the largest strongly connected component. See docs/ROUNDTRIP_SPANNERS.md.
"""
from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "benchmarks")]
import run_spanner_benchmark as R  # noqa: E402

RTOL = 1e-9


class Network:
    """Strongly connected network with arc weights W of shape (|E|, hours)."""

    def __init__(self, G: nx.DiGraph, attr: str = "tt"):
        core = max(nx.strongly_connected_components(G), key=len)
        self.G = G.subgraph(core).copy()
        nodes = {x: i for i, x in enumerate(self.G)}
        self.arcs = list(self.G.edges())
        self.n, self.m = len(nodes), len(self.arcs)
        self.a = np.array([nodes[u] for u, _ in self.arcs])
        self.b = np.array([nodes[v] for _, v in self.arcs])
        W = np.array([self.G[u][v][attr] for u, v in self.arcs], dtype=float)
        if not (np.isfinite(W).all() and (W > 0).all()):
            raise ValueError("arc weights must be finite and positive")
        self.W = W
        self.H = np.unique(W, axis=1)  # identical hours need one check only

    def matrices(self, keep: np.ndarray):
        """One CSR matrix per distinct hour plus the arc -> data-slot map."""
        idx = np.flatnonzero(keep)
        tag = csr_matrix((idx + 1, (self.a[idx], self.b[idx])), shape=(self.n, self.n))
        slot = np.full(self.m, -1)
        slot[tag.data - 1] = np.arange(tag.nnz)
        mats = [csr_matrix((self.H[tag.data - 1, h], tag.indices, tag.indptr),
                           shape=tag.shape) for h in range(self.H.shape[1])]
        return mats, slot

    def distances(self, keep: np.ndarray):
        return [dijkstra(C) for C in self.matrices(keep)[0]]


def minimal_spanner(net: Network, t: float, mode: str, order, start=None, beta=np.inf):
    """Delete arcs in `order` whenever the spanner condition survives.

    In roundtrip mode, `beta` additionally caps every one-way stretch.
    """
    if mode not in ("oneway", "roundtrip") or t < 1:
        raise ValueError("mode must be oneway/roundtrip and t >= 1")
    if beta < 1:
        raise ValueError("beta must be >= 1")
    keep = np.ones(net.m, bool) if start is None else start.copy()
    base = net.distances(np.ones(net.m, bool))
    bound = [t * (d if mode == "oneway" else d + d.T) * (1 + RTOL) for d in base]
    cap = None if mode == "oneway" or np.isinf(beta) else [beta * d * (1 + RTOL) for d in base]
    mats, slot = net.matrices(keep)
    D = [dijkstra(C) for C in mats]
    for h, d in enumerate(D):
        if ((d if mode == "oneway" else d + d.T) > bound[h]).any():
            raise ValueError("start solution violates the spanner condition")
        if cap is not None and (d > cap[h]).any():
            raise ValueError("start solution violates the one-way cap")

    for e in order:
        if not keep[e]:
            continue
        a, b, k = net.a[e], net.b[e], slot[e]
        saved, ok = [], True
        for h, C in enumerate(mats):
            w = C.data[k]
            C.data[k] = np.inf
            saved.append((h, w, None, None))
            # Only sources with a shortest path through (a, b) can change.
            rows = np.flatnonzero(D[h][:, a] + w <= D[h][:, b] * (1 + RTOL))
            if rows.size == 0:
                continue
            # Cheap rejection test on the arc's own endpoints.
            ends = dijkstra(C, indices=[a, b])
            own = ends[0, b] if mode == "oneway" else ends[0, b] + D[h][b, a]
            if own > bound[h][a, b]:  # d(b, a) never uses arc a->b
                ok = False
                break
            new = dijkstra(C, indices=rows)
            saved[-1] = (h, w, rows, D[h][rows].copy())
            D[h][rows] = new
            value = new if mode == "oneway" else new + D[h][:, rows].T
            if (value > bound[h][rows]).any() or (
                    cap is not None and (new > cap[h][rows]).any()):
                ok = False
                break
        if ok:
            keep[e] = False
        else:
            for h, w, rows, old in saved:
                mats[h].data[k] = w
                if rows is not None:
                    D[h][rows] = old
    return keep


def metrics(net: Network, keep: np.ndarray) -> dict:
    """Recompute from scratch the stretches actually attained by the arc set."""
    off = ~np.eye(net.n, dtype=bool)
    one = rt = mean = 0.0
    for d, h in zip(net.distances(np.ones(net.m, bool)), net.distances(keep)):
        s = h[off] / d[off]
        one, mean = max(one, s.max()), mean + s.mean()
        rt = max(rt, ((h + h.T)[off] / (d + d.T)[off]).max())
    mean_w = net.W.mean(axis=1)
    return dict(kept_pct=100 * keep.mean(),
                kept_cost_pct=100 * mean_w[keep].sum() / mean_w.sum(),
                max_oneway=float(one), mean_oneway=float(mean / net.H.shape[1]),
                max_roundtrip=float(rt))


def evaluate(net: Network, t: float, seeds: int) -> list:
    longest = np.argsort(-net.W.max(axis=1), kind="stable")
    orders = [("longest_first", longest)]
    for s in range(seeds):
        p = list(range(net.m))
        random.Random(s).shuffle(p)
        orders.append((f"random_{s}", p))

    greedy = R.delay_bounded_greedy_spanner(net.G, t, attr="tt", show_progress=False)
    rows = []

    def record(method, order, keep, seconds):
        rows.append(dict(t=t, method=method, order=order, seconds=round(seconds, 2),
                         **metrics(net, keep)))

    record("greedy_oneway_repo", "temporal_max",
           np.array([greedy.has_edge(u, v) for u, v in net.arcs]),
           greedy.graph["build_seconds"])
    for name, order in orders:
        clock = time.perf_counter()
        one = minimal_spanner(net, t, "oneway", order)
        record("minimal_oneway", name, one, time.perf_counter() - clock)
        for method, start in (("minimal_roundtrip", None), ("roundtrip_from_oneway", one)):
            clock = time.perf_counter()
            keep = minimal_spanner(net, t, "roundtrip", order, start)
            record(method, name, keep, time.perf_counter() - clock)
    return rows


def frontier(net: Network, t: float, factors) -> list:
    """Trade-off between retained arcs and the one-way cap beta = factor * t."""
    order = np.argsort(-net.W.max(axis=1), kind="stable")
    one = minimal_spanner(net, t, "oneway", order)
    rows = []
    for f in factors:
        keep = minimal_spanner(net, t, "roundtrip", order, one, beta=f * t)
        rows.append(dict(t=t, beta=f * t, **metrics(net, keep)))
    return rows


def load(source: str) -> nx.DiGraph:
    if source == "metrla":
        import literature_benchmarks as LB
        from calibration import mu_calibration as M
        cache = os.path.join(ROOT, "results", "calibration", "cache")
        speeds = M.load_speeds(os.path.join(ROOT, "data", "metr-la.h5"))
        M.load_graph(speeds, cache)
        return LB.load_metrla(os.path.join(cache, "metr-la.csv"), cache)
    if source.startswith("synthetic:"):
        name = source.split(":", 1)[1]
        spec = next(c for c in R._select_cities(False) if c["name"] == name)
        return R.build_city_network(spec, grid_n=13, force_synthetic=True, use_cache=False)
    with open(source, "rb") as fh:  # only load pickles you created yourself
        return pickle.load(fh)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", help="metrla | synthetic:<City> | path/to/graph.pkl")
    ap.add_argument("--t", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--seeds", type=int, default=3, help="random deletion orders")
    ap.add_argument("--frontier", type=float, nargs="+", metavar="F",
                    help="only run the capped variant with beta = F * t (F >= 1)")
    ap.add_argument("--max-nodes", type=int, default=1500)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "roundtrip"))
    args = ap.parse_args()
    net = Network(load(args.source))
    if net.n > args.max_nodes:
        ap.error(f"{net.n} nodes exceeds --max-nodes (dense all-pairs matrices)")
    tag = os.path.splitext(os.path.basename(args.source.replace(":", "_")))[0]
    if args.frontier:
        args.out = os.path.join(args.out, "frontier")
    os.makedirs(args.out, exist_ok=True)
    print(f"{tag}: |V|={net.n} |E|={net.m} distinct hours={net.H.shape[1]}", flush=True)
    rows = []
    for t in args.t:
        new = (frontier(net, t, args.frontier) if args.frontier
               else evaluate(net, t, args.seeds))
        rows += [dict(network=tag, nodes=net.n, arcs=net.m, **r) for r in new]
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"{tag}.csv"), index=False)
        print(pd.DataFrame(new).drop(columns="t").to_string(index=False), f"\n^ t={t}", flush=True)


if __name__ == "__main__":
    main()
