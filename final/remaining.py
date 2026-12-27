#!/usr/bin/env python3
"""Baselines, emergency-response evaluation and runtime scaling (resumable stages)."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import resource
import sys
import time
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "extensions")]
from e7_lib import xy_of  # noqa: E402
from final import run_all as F  # noqa: E402
from final import segment_faults as SF  # noqa: E402
from paper.make_tables import table  # noqa: E402
from roundtrip import roundtrip_spanner as S  # noqa: E402

RHO, BASES, DISCS = 150.0, 5, 200


# --- baselines ----------------------------------------------------------------
def one_weight_greedy(net, t, column):
    view = SimpleNamespace(n=net.n, m=net.m, a=net.a, b=net.b, H=column[:, None])
    return F.fault_greedy(view, t, [])


def union_hourly(net, t):
    """Union of one static greedy spanner per hour: certified for every hour."""
    keep = np.zeros(net.m, bool)
    for h in range(net.H.shape[1]):
        keep |= one_weight_greedy(net, t, net.H[:, h])
    return keep


def hub_trees(net, k, seed=0):
    """Union of in- and out- shortest-path trees of k random hubs (no t guarantee)."""
    keep = np.zeros(net.m, bool)
    hubs = random.Random(seed).sample(range(net.n), min(k, net.n))
    arc = {(int(u), int(v)): e for e, (u, v) in enumerate(zip(net.a, net.b))}
    mats = net.matrices(np.ones(net.m, bool))[0]
    for C in mats:
        for forward, M in ((True, C), (False, C.T.tocsr())):
            _, pred = dijkstra(M, indices=hubs, return_predecessors=True)
            for row in pred:
                for node in np.flatnonzero(row >= 0):
                    parent, node = int(row[node]), int(node)
                    keep[arc[(parent, node) if forward else (node, parent)]] = True
    return keep


def baselines_job(net, t):
    one = F.reverse_delete(net, t, "oneway")
    designs = {
        "joint_oneway": one,
        "joint_roundtrip": F.reverse_delete(net, t, "roundtrip", one),
        "joint_roundtrip_cap2t": S.minimal_spanner(
            net, t, "roundtrip", np.argsort(-net.W.max(axis=1), kind="stable"), one, beta=2 * t),
        "union_hourly_greedy": union_hourly(net, t),
        "static_mean_greedy": one_weight_greedy(net, t, net.W.mean(axis=1)),
        **{f"hub_trees_{k}": hub_trees(net, k) for k in (1, 4, 16)},
    }
    rows = []
    for name, keep in designs.items():
        m = S.metrics(net, keep)
        rows.append(dict(design=name, kept_pct=m["kept_pct"], max_oneway=m["max_oneway"],
                         max_roundtrip=m["max_roundtrip"],
                         meets_oneway=m["max_oneway"] <= t * (1 + 1e-8),
                         meets_roundtrip=m["max_roundtrip"] <= t * (1 + 1e-8)))
    return rows


# --- emergency response -------------------------------------------------------
def choose_bases(net, k):
    """Farthest-point placement on mean travel time in G."""
    C = csr_matrix((net.W.mean(axis=1), (net.a, net.b)), shape=(net.n, net.n))
    bases = [0]
    while len(bases) < min(k, net.n):
        bases.append(int(np.argmax(dijkstra(C, indices=bases, min_only=True))))
    return bases


def legs(net, keep, failed, h, bases):
    """(base -> node, node -> base) times, nearest base, in H minus failed arcs."""
    alive = keep.copy()
    alive[list(failed)] = False
    idx = np.flatnonzero(alive)
    C = csr_matrix((net.W[idx, h], (net.a[idx], net.b[idx])), shape=(net.n, net.n))
    return (dijkstra(C, indices=bases, min_only=True),
            dijkstra(C.T.tocsr(), indices=bases, min_only=True))


def response_metrics(net, keep, faults, hours, bases):
    ratios = {"outbound": [], "return": [], "cycle": []}
    lost = total = 0
    full = np.ones(net.m, bool)
    for failed in faults:
        for h in hours:
            g, x = legs(net, full, failed, h, bases), legs(net, keep, failed, h, bases)
            ok = np.isfinite(g[0]) & np.isfinite(g[1]) & (g[0] + g[1] > 0)
            ok[bases] = False
            served = ok & np.isfinite(x[0]) & np.isfinite(x[1])
            total += int(ok.sum())
            lost += int((ok & ~served).sum())
            ratios["outbound"] += list(x[0][served] / g[0][served])
            ratios["return"] += list(x[1][served] / g[1][served])
            ratios["cycle"] += list((x[0] + x[1])[served] / (g[0] + g[1])[served])
    out = dict(sites_lost_pct=100 * lost / total if total else math.nan)
    for name, r in ratios.items():
        out[f"{name}_p95"] = float(np.quantile(r, 0.95)) if r else math.nan
        out[f"{name}_max"] = float(max(r)) if r else math.nan
    return out


def crisis_job(net, t):
    xy = xy_of(net.G, list(net.G))
    p, q = xy[net.a], xy[net.b]
    rng = random.Random(0)
    centres = []
    for _ in range(DISCS):
        r, angle = RHO * math.sqrt(rng.random()), 2 * math.pi * rng.random()
        centres.append(xy[rng.randrange(net.n)] + (r * math.cos(angle), r * math.sin(angle)))
    faults = SF.segment_family(p, q, centres, RHO)
    mean = net.W.mean(axis=0)
    hours = sorted({int(np.argmin(mean)), int(np.argmax(mean))})
    bases = choose_bases(net, BASES)
    one = F.reverse_delete(net, t, "oneway")
    designs = {
        "oneway": one,
        "roundtrip": F.reverse_delete(net, t, "roundtrip", one),
        "roundtrip_cap2t": S.minimal_spanner(
            net, t, "roundtrip", np.argsort(-net.W.max(axis=1), kind="stable"), one, beta=2 * t),
        "fault_robust_oneway": SF.greedy(net, t, SF.segment_family(p, q, xy, RHO)),
    }
    return [dict(design=name, kept_pct=100 * float(keep.mean()),
                 **response_metrics(net, keep, faults, hours, bases))
            for name, keep in designs.items()]


# --- runtime (one fresh process per measurement, run sequentially) -------------
def runtime_job(net, t):
    rows = []
    start = time.perf_counter()
    one = F.reverse_delete(net, t, "oneway")
    rows.append(dict(design="oneway", seconds=time.perf_counter() - start))
    start = time.perf_counter()
    F.reverse_delete(net, t, "roundtrip", one)
    rows.append(dict(design="roundtrip", seconds=time.perf_counter() - start))
    for r in rows:
        r.update(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                 load_1min=os.getloadavg()[0])
    return rows


STAGES = {"baselines": (baselines_job, (1.5, 2.0, 3.0)),
          "crisis": (crisis_job, (1.5, 2.0, 3.0)),
          "runtime": (runtime_job, (2.0,))}


def run_job(job):
    stage, tag, source, t, out = job
    target = os.path.join(out, "jobs", f"{stage}_{tag}_t{t}.json")
    if not os.path.exists(target):
        net = S.Network(S.load(source))
        rows = [dict(network=tag, nodes=net.n, arcs=net.m, t=t, **r)
                for r in STAGES[stage][0](net, t)]
        with open(target + ".tmp", "w") as fh:
            json.dump(rows, fh)
        os.replace(target + ".tmp", target)
    return f"{stage} {tag} t={t}"


# --- report -------------------------------------------------------------------
def load_rows(out, stage):
    rows = [r for f in sorted(glob.glob(os.path.join(out, "jobs", f"{stage}_*.json")))
            for r in json.load(open(f))]
    return pd.DataFrame(rows)


def scaling_fit(x, y, groups, reps=2000, seed=0):
    """Log-log slope with a bootstrap interval that resamples whole cities."""
    lx, ly = np.log(x), np.log(y)
    names = sorted(set(groups))
    members = {g: np.flatnonzero(groups == g) for g in names}
    rng, slopes = np.random.default_rng(seed), []
    for _ in range(reps):
        idx = np.concatenate([members[g] for g in rng.choice(names, len(names))])
        if np.ptp(lx[idx]) > 0:
            slopes.append(np.polyfit(lx[idx], ly[idx], 1)[0])
    return (np.polyfit(lx, ly, 1)[0], *np.quantile(slopes, [0.025, 0.975]))


def report(out, tex_path):
    text, tex = [], ["% Generated by final/remaining.py. Do not edit."]
    specs = (("baselines", ["kept_pct", "max_oneway", "max_roundtrip"],
              "Baselines (median over networks of size and attained stretch)."),
             ("crisis", ["kept_pct", "sites_lost_pct", "outbound_p95", "return_p95",
                         "cycle_p95", "cycle_max"],
              "Emergency response under 150\\,m segment-intersection faults (medians)."))
    for stage, cols, caption in specs:
        df = load_rows(out, stage)
        if df.empty:
            continue
        df.to_csv(os.path.join(out, f"{stage}.csv"), index=False)
        g = df.groupby(["t", "design"])[cols].median().round(2)
        text.append(f"## {stage}: medians over {df.network.nunique()} networks\n"
                    f"```\n{g.to_string()}\n```\n")
        head = " & ".join(["$t$", "Design"] + [c.replace("_", " ").replace("pct", "\\%")
                                              for c in cols])
        tex.append(table(f"tab:{stage}", caption, "ll" + "r" * len(cols), head,
                         [(f"{t:g}", d.replace("_", " "), *[f"{v:.2f}" for v in row])
                          for (t, d), row in zip(g.index, g.to_numpy())]))
    df = load_rows(out, "runtime")
    if not df.empty:
        df.to_csv(os.path.join(out, "runtime.csv"), index=False)
        rows = []
        for design, g in df.groupby("design"):
            if g.arcs.nunique() < 3:
                continue
            city = g.network.str.replace(r"_\d+$", "", regex=True).to_numpy()
            s, lo, hi = scaling_fit(g.arcs.to_numpy(), g.seconds.to_numpy(), city)
            rows.append((design, len(g), f"{g.arcs.min()}--{g.arcs.max()}", f"{s:.2f}",
                         f"[{lo:.2f}, {hi:.2f}]", f"{g.peak_rss_mb.max():.0f}"))
        text.append("## runtime: seconds ~ arcs^slope (empirical, t = 2)\n```\n"
                    + "\n".join("  ".join(map(str, r)) for r in rows) + "\n```\n")
        if rows:
            tex.append(table("tab:runtime", "Empirical scaling of reverse deletion "
                             "($t=2$, one core).", "lrrrrr",
                             "Condition & Networks & Arcs & Exponent & 95\\% CI & Peak MB", rows))
    with open(os.path.join(out, "REPORT.md"), "w") as fh:
        fh.write("\n".join(text))
    with open(tex_path, "w") as fh:
        fh.write("\n".join(tex))
    print("\n".join(text))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=[*STAGES, "report"])
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "remaining"))
    ap.add_argument("--tex", default=os.path.join(ROOT, "paper", "tables_extra.tex"))
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "jobs"), exist_ok=True)
    if args.stage == "report":
        report(args.out, args.tex)
        return
    graphs = ([(s.replace(":", "_"), s) for s in args.sources] if args.sources else
              F.discover(os.path.join(ROOT, "cache_osm"), 900)
              + F.discover(os.path.join(ROOT, "cache_osm_large"), 1500))
    if not graphs:
        ap.error("no graphs: run final/select_osm.py first")
    jobs = [(args.stage, tag, src, t, args.out) for tag, src in graphs
            for t in STAGES[args.stage][1]]
    workers = 1 if args.stage == "runtime" else args.workers
    with Pool(workers, maxtasksperchild=1 if args.stage == "runtime" else None) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
