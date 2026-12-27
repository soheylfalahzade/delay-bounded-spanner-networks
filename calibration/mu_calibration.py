#!/usr/bin/env python3
"""Calibrate per-arc travel-time envelopes and multipliers mu_e from METR-LA.

For arc e = (i, j) and observation k, speed is the mean of the two endpoint
sensor speeds (the convention of benchmarks/literature_benchmarks.load_metrla)
and travel time is length_e / speed. A reading of 0 is missing. With coverage q:

    lo_e = Quantile_{1-q}(tt_e),  hi_e = Quantile_q(tt_e),  mu_e = hi_e / lo_e

q = 1 gives the observed minimum and maximum. Envelopes are fitted on the first
part of the record and checked on the remaining (held-out) part.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import warnings

import h5py
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "benchmarks"), os.path.join(ROOT, "extensions")]
import literature_benchmarks as LB          # noqa: E402
import robust_certificate as RC             # noqa: E402
import run_spanner_benchmark as R           # noqa: E402

H5_URL = ("https://raw.githubusercontent.com/deepkashiwa20/DL-Traff-Graph/"
          "main/METRLA/metr-la.h5")
H5_SHA256 = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"
MPH = 0.44704


def load_speeds(path: str) -> pd.DataFrame:
    """Return speeds (mph) indexed by time; missing readings are NaN."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        urllib.request.urlretrieve(H5_URL, path)
    with open(path, "rb") as fh:
        if hashlib.sha256(fh.read()).hexdigest() != H5_SHA256:
            raise ValueError(f"checksum mismatch for {path}")
    with h5py.File(path, "r") as fh:
        g = fh["df"]
        df = pd.DataFrame(g["block0_values"][:],
                          index=pd.to_datetime(g["axis1"][:]),
                          columns=[c.decode() for c in g["block0_items"][:]])
    return df.where(df > 0)


def load_graph(speeds: pd.DataFrame, cache: str):
    """Arc set and lengths exactly as in the repository's METR-LA benchmark."""
    os.makedirs(cache, exist_ok=True)
    csv = os.path.join(cache, "metr-la.csv")
    if not os.path.exists(csv):
        speeds.fillna(0.0).to_csv(csv)
    G = LB.load_metrla(csv, cache)
    # Node i of G is the i-th sensor id that is present in the speed table.
    ids = open(os.path.join(cache, "graph_sensor_ids.txt")).read().strip().split(",")
    return G, [s for s in ids if s in speeds.columns]


def arc_travel_times(G, ids, speeds: pd.DataFrame):
    """(arcs, matrix T x |E| of travel times in seconds, NaN if unobserved)."""
    arcs = list(G.edges())
    V = speeds[ids].to_numpy() * MPH
    i, j = np.array(arcs).T
    length = np.array([G[u][v]["length"] for u, v in arcs])
    return arcs, length / (0.5 * (V[:, i] + V[:, j]))


def envelope(tt: np.ndarray, hours: np.ndarray, q: float, hourly: bool):
    """Return (lo, hi), each of shape (|E|, 24) if hourly else (|E|, 1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        glo, ghi = np.nanquantile(tt, [1 - q, q], axis=0)
        if np.isnan(glo).any():
            raise ValueError("an arc has no observation in the fitting window")
        if not hourly:
            return glo[:, None], ghi[:, None]
        lo = np.full((tt.shape[1], 24), np.nan)
        hi = lo.copy()
        for h in np.unique(hours):
            lo[:, h], hi[:, h] = np.nanquantile(tt[hours == h], [1 - q, q], axis=0)
    gap = np.isnan(lo)                      # hour never observed for an arc
    lo[gap] = np.broadcast_to(glo[:, None], lo.shape)[gap]
    hi[gap] = np.broadcast_to(ghi[:, None], hi.shape)[gap]
    return lo, hi


def robust_spanner(G, arcs, lo, hi, t: float):
    for k, (u, v) in enumerate(arcs):
        G[u][v]["lo"], G[u][v]["hi"] = lo[k].tolist(), hi[k].tolist()
    return RC.robust_greedy(G, t, hours=range(lo.shape[1]))


def violations(G, arcs, kept, lo, hi, t: float, hours=None) -> int:
    """Re-check on the final H: removed arcs without a detour <= t*lo."""
    idx = {e: k for k, e in enumerate(arcs)}
    adj = {n: {} for n in G.nodes()}
    for u, v in kept:
        adj[u][v] = hi[idx[u, v]]
    hours = range(lo.shape[1]) if hours is None else hours
    return sum(
        any(R.bounded_dijkstra(adj, u, v, h, t * lo[k, h]) > t * lo[k, h] + RC.EPS
            for h in hours)
        for k, (u, v) in enumerate(arcs) if v not in adj[u])


def forced_count(G, arcs, lo, hi, t: float) -> int:
    """Arcs that every robust t-spanner must contain (no detour in G - e)."""
    idx = {e: k for k, e in enumerate(arcs)}
    adj = {n: {} for n in G.nodes()}
    for u, v in arcs:
        adj[u][v] = hi[idx[u, v]]
    total = 0
    for k, (u, v) in enumerate(arcs):
        own = adj[u].pop(v)
        total += any(R.bounded_dijkstra(adj, u, v, h, t * lo[k, h]) > t * lo[k, h] + RC.EPS
                     for h in range(lo.shape[1]))
        adj[u][v] = own
    return total


def heldout(arcs, G, kept, tt, hours, hi, t: float, stride: int) -> float:
    """Share of (snapshot, removed arc) tests violating the t bound.

    Unobserved detour arcs are set to their envelope maximum.
    """
    idx = {e: k for k, e in enumerate(arcs)}
    kept_set = set(kept)
    bad = total = 0
    for s in range(0, len(tt), stride):
        col = hours[s] if hi.shape[1] == 24 else 0
        now = np.where(np.isnan(tt[s]), hi[:, col], tt[s])
        adj = {n: {} for n in G.nodes()}
        for u, v in kept:
            adj[u][v] = (now[idx[u, v]],)
        for k, (u, v) in enumerate(arcs):
            if (u, v) in kept_set or np.isnan(tt[s, k]):
                continue
            budget = t * tt[s, k]
            total += 1
            bad += R.bounded_dijkstra(adj, u, v, 0, budget) > budget + RC.EPS
    return float(bad / total) if total else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--h5", default=os.path.join(ROOT, "data", "metr-la.h5"))
    ap.add_argument("--q", type=float, nargs="+", default=[0.95, 0.99, 1.0])
    ap.add_argument("--t", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--train-frac", type=float, default=0.75)
    ap.add_argument("--stride", type=int, default=37,
                    help="held-out snapshot subsampling step")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "calibration"))
    args = ap.parse_args()
    if not (all(0.5 <= q <= 1 for q in args.q) and 0 < args.train_frac < 1
            and args.stride >= 1 and all(t >= 1 for t in args.t)):
        ap.error("need q in [0.5,1], train-frac in (0,1), stride >= 1, t >= 1")
    os.makedirs(args.out, exist_ok=True)

    speeds = load_speeds(args.h5)
    G, ids = load_graph(speeds, os.path.join(args.out, "cache"))
    arcs, tt = arc_travel_times(G, ids, speeds)
    hours = speeds.index.hour.to_numpy()
    cut = int(len(tt) * args.train_frac)
    print(f"|V|={G.number_of_nodes()} |E|={len(arcs)} train={cut} test={len(tt)-cut}")

    per_arc, rows = [], []
    for q in args.q:
        for mode in ("static", "hourly"):
            lo, hi = envelope(tt[:cut], hours[:cut], q, mode == "hourly")
            mu = hi / lo
            test = tt[cut:]
            col = hours[cut:] if mode == "hourly" else np.zeros(len(test), int)
            seen = ~np.isnan(test)
            inside = (test >= lo.T[col] - 1e-9) & (test <= hi.T[col] + 1e-9)
            coverage = float(inside[seen].mean())
            per_arc += [dict(u=ids[u], v=ids[v], mode=mode, q=q,
                             hour=h if mode == "hourly" else "all",
                             lo_s=lo[k, h], hi_s=hi[k, h], mu=mu[k, h])
                        for k, (u, v) in enumerate(arcs) for h in range(lo.shape[1])]
            for t in args.t:
                kept = robust_spanner(G, arcs, lo, hi, t)
                rows.append(dict(
                    mode=mode, q=q, t=t,
                    mu_median=float(np.median(mu)),
                    mu_p95=float(np.quantile(mu, 0.95)), mu_max=float(mu.max()),
                    kept_pct=100 * len(kept) / len(arcs),
                    forced_pct=100 * forced_count(G, arcs, lo, hi, t) / len(arcs),
                    certificate_violations=violations(G, arcs, kept, lo, hi, t),
                    heldout_coverage=coverage,
                    heldout_violation_rate=heldout(arcs, G, kept, test, hours[cut:],
                                                   hi, t, args.stride)))
                print(rows[-1], flush=True)

    pd.DataFrame(per_arc).to_csv(os.path.join(args.out, "mu_per_arc.csv.gz"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "mu_summary.csv"), index=False)
    with open(os.path.join(args.out, "mu_run.json"), "w") as fh:
        json.dump(dict(vars(args), sha256=H5_SHA256, nodes=G.number_of_nodes(),
                       arcs=len(arcs), train=cut, test=len(tt) - cut), fh, indent=2)


if __name__ == "__main__":
    main()
